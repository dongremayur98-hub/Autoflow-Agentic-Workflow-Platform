import asyncio

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage
from sqlalchemy import text

from autoflow import approvals, audit, workflows
from autoflow.api import app
from autoflow.api.deps import get_graph
from autoflow.db import engine
from autoflow.graph import config_for, run_graph
from autoflow.state import WorkflowState

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def empty_workflows(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, audit_events"))


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


# ASGITransport skips the lifespan and runs the app in the test's event loop; the `database` fixture opens the pool.
@pytest.fixture
async def client(actor_keys, app_graph):
    app.state.graph = app_graph
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", headers=bearer(actor_keys["admin"])) as c:
        yield c


@pytest.fixture
async def anonymous(app_graph):
    app.state.graph = app_graph
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def create(client, request="do x", headers=None) -> dict:
    r = await client.post("/workflows", json={"request": request}, headers=headers)
    assert r.status_code == 202
    return await settle(client, r.json()["id"], headers=headers)


async def pending_of(client, wid) -> dict:
    return (await client.get(f"/workflows/{wid}")).json().get("pending") or {}


async def decide(client, wid, decision="approve", feedback="", pending=None, headers=None):
    if pending is None:
        pending = await pending_of(client, wid)
    body = {"decision": decision, "payload_hash": pending.get("payload_hash", ""), "feedback": feedback}
    return await client.post(f"/workflows/{wid}/approvals/{pending.get('approval_id', 'none')}", json=body, headers=headers)


async def reconcile(client, wid, answer, interrupt_id=None, headers=None):
    if interrupt_id is None:
        interrupt_id = (await client.get(f"/workflows/{wid}")).json().get("interrupt_id") or ""
    body = {"answer": answer, "interrupt_id": interrupt_id}
    return await client.post(f"/workflows/{wid}/reconcile", json=body, headers=headers)


async def resume(client, wid, headers=None):
    return await client.post(f"/workflows/{wid}/resume", headers=headers)


async def settle(client, wid, headers=None) -> dict:
    for _ in range(10):
        body = (await client.get(f"/workflows/{wid}", params={"wait": 10}, headers=headers)).json()
        if body["status"] not in ("queued", "running"):
            return body
    raise AssertionError(f"workflow {wid} never settled")


def error_of(r) -> tuple[str, str]:
    body = r.json()
    assert set(body) == {"code", "message", "request_id"}
    assert body["request_id"] == r.headers["X-Request-ID"]
    return body["code"], body["message"]


# --- the 202 contract, Idempotency-Key, wait and list ---


async def test_create_returns_202_queued_then_poll_until_awaiting_approval(client, fake, worker):
    r = await client.post("/workflows", json={"request": "do x"})
    assert r.status_code == 202
    body = r.json()
    assert (body["status"], body["plan"], body["pending"], body["error"]) == ("queued", [], None, None)
    body = await settle(client, body["id"])
    assert body["status"] == "awaiting approval"
    assert body["plan"] == ["research the market", "write the memo"]
    assert body["pending"]["kind"] == "plan" and body["pending"]["approval_id"]


async def test_idempotency_key_twice_returns_the_same_workflow_and_one_plan_call(client, fake, worker):
    first = await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": "k1"})
    again = await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": "k1"})
    assert (first.status_code, again.status_code) == (202, 200)
    assert again.json()["id"] == first.json()["id"]
    assert (await settle(client, first.json()["id"]))["status"] == "awaiting approval"
    assert len(fake.plan_prompts) == 1
    assert len(await workflows.list_workflows()) == 1


async def test_idempotency_key_with_a_different_request_is_409(client, fake):
    await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": "k1"})
    r = await client.post("/workflows", json={"request": "do y"}, headers={"Idempotency-Key": "k1"})
    assert r.status_code == 409 and error_of(r)[0] == "conflict"
    assert [w.request for w in await workflows.list_workflows()] == ["do x"]


async def test_idempotency_key_from_another_actor_is_independent(client, actor_keys, fake):
    one = await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": "k1"})
    other = await client.post(
        "/workflows", json={"request": "do x"}, headers={"Idempotency-Key": "k1", **bearer(actor_keys["requester"])}
    )
    assert (one.status_code, other.status_code) == (202, 202)
    assert one.json()["id"] != other.json()["id"]


async def test_blank_or_overlong_idempotency_key_is_422(client, fake):
    for key in ["", "   ", "k" * 129]:
        r = await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": key})
        assert r.status_code == 422 and error_of(r)[0] == "invalid_request"
    assert await workflows.list_workflows() == []
    r = await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": " " + "k" * 128 + " "})
    assert r.status_code == 202


async def test_wait_returns_current_status_when_nothing_changes(client, fake):
    wid = (await client.post("/workflows", json={"request": "do x"})).json()["id"]
    started = asyncio.get_running_loop().time()
    r = await client.get(f"/workflows/{wid}", params={"wait": 1})
    elapsed = asyncio.get_running_loop().time() - started
    assert r.status_code == 200 and r.json()["status"] == "queued"
    assert 0.9 <= elapsed < 3
    assert (await client.get(f"/workflows/{wid}", params={"wait": 31})).status_code == 422


async def test_list_filters_by_status_and_paginates(client, actor_keys, fake):
    ids = [(await client.post("/workflows", json={"request": f"r{n}"})).json()["id"] for n in range(3)]
    assert await workflows.transition(ids[0], (workflows.QUEUED,), status=workflows.STOPPED)
    newest_first = list(reversed(ids))
    assert [w["id"] for w in (await client.get("/workflows")).json()] == newest_first
    stopped = (await client.get("/workflows", params={"status": "stopped"})).json()
    assert [(w["id"], w["status"]) for w in stopped] == [(ids[0], "stopped")]
    page = (await client.get("/workflows", params={"limit": 1, "offset": 1})).json()
    assert [w["id"] for w in page] == newest_first[1:2]
    for bad in [{"limit": 0}, {"limit": 101}, {"offset": -1}]:
        assert (await client.get("/workflows", params=bad)).status_code == 422


async def test_list_does_not_read_checkpoints(client, app_graph, fake, monkeypatch):
    await client.post("/workflows", json={"request": "do x"})

    async def boom(*args, **kwargs):
        raise AssertionError("list must not read checkpoints")

    monkeypatch.setattr(app_graph, "aget_state", boom)
    r = await client.get("/workflows")
    assert r.status_code == 200 and len(r.json()) == 1


async def test_error_body_shape_for_401_403_404_409_422(client, anonymous, actor_keys, fake):
    await client.post("/workflows", json={"request": "do x"}, headers={"Idempotency-Key": "k1"})
    responses = {
        "unauthorized": await anonymous.get("/workflows"),
        "forbidden": await client.post(
            "/workflows/any/approvals/x",
            json={"decision": "approve", "payload_hash": "h"},
            headers=bearer(actor_keys["requester"]),
        ),
        "not_found": await client.get("/workflows/nope"),
        "conflict": await client.post("/workflows", json={"request": "do y"}, headers={"Idempotency-Key": "k1"}),
        "invalid_request": await client.post("/workflows", json={"request": " "}),
    }
    statuses = {"unauthorized": 401, "forbidden": 403, "not_found": 404, "conflict": 409, "invalid_request": 422}
    for code, r in responses.items():
        assert r.status_code == statuses[code]
        assert error_of(r)[0] == code
    assert len({r.json()["request_id"] for r in responses.values()}) == len(responses)
    assert responses["unauthorized"].headers["WWW-Authenticate"] == "Bearer"


async def test_unhandled_exception_is_a_generic_500(client, fake):
    def broken_graph():
        raise RuntimeError("secret-token-123")

    app.dependency_overrides[get_graph] = broken_graph
    try:
        r = await client.get("/workflows/anything")
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 500
    assert error_of(r) == ("internal_error", "Something went wrong")
    assert "secret-token-123" not in r.text


async def test_422_does_not_echo_the_submitted_value(client, fake):
    r = await client.post("/workflows", json={"request": ["secret-value-xyz"]})
    assert r.status_code == 422
    code, message = error_of(r)
    assert code == "invalid_request" and "request" in message
    assert "secret-value-xyz" not in r.text


async def test_workflow_without_a_row_is_404(client, actor_keys, app_graph, fake):
    await run_graph(app_graph, WorkflowState(request="graph only"), config_for("graph-only"))
    for headers in [None, bearer(actor_keys["approver"]), bearer(actor_keys["requester"])]:
        r = await client.get("/workflows/graph-only", headers=headers)
        assert r.status_code == 404 and error_of(r) == ("not_found", "Workflow not found")


async def test_create_returns_plan_awaiting_approval(client, fake, worker):
    r = await client.post("/workflows", json={"request": "do x"})
    assert r.status_code == 202
    body = await settle(client, r.json()["id"])
    assert body["status"] == "awaiting approval"
    assert body["plan"] == ["research the market", "write the memo"]
    assert body["results"] == [] and body["error"] is None
    assert body["pending"]["kind"] == "plan"
    assert body["pending"]["approval_id"] and body["pending"]["payload_hash"]
    assert (await client.get(f"/workflows/{body['id']}")).json() == body


async def test_create_rejects_blank_request(client, fake):
    assert (await client.post("/workflows", json={"request": "   "})).status_code == 422
    assert await workflows.list_workflows() == []


async def test_planner_failure_is_reported_not_500(client, fake, worker):
    fake.steps = None
    body = await create(client)
    assert body["status"] == "stopped"
    # Only the class name: the exception text could hold a secret.
    assert body["error"] == "Run stopped (ValueError); resume to retry"


async def test_get_unknown_workflow_is_404(client):
    r = await client.get("/workflows/nope")
    assert r.status_code == 404 and error_of(r) == ("not_found", "Workflow not found")


@pytest.fixture
async def wid(client, fake, worker):
    return (await create(client))["id"]


# --- authentication and roles ---


async def test_no_key_is_401_and_audited(anonymous, actor_keys, fake):
    for r in [await anonymous.get("/workflows"), await anonymous.post("/workflows", json={"request": "do x"})]:
        assert r.status_code == 401
        assert error_of(r) == ("unauthorized", "Invalid or missing API key")
    assert await workflows.list_workflows() == []
    events = await audit.events("auth_failed")
    assert [e.detail for e in events] == [{"reason": "missing header"}] * 2


async def test_bad_key_is_401(anonymous, actor_keys):
    admin_key = actor_keys["admin"]
    tries = [
        ({"Authorization": "Bearer af_not_a_real_key"}, "unknown key"),
        ({"Authorization": f"Basic {admin_key}"}, "not a bearer token"),
        ({"Authorization": admin_key}, "not a bearer token"),
        ({"Authorization": "Bearer "}, "not a bearer token"),
    ]
    for headers, _ in tries:
        r = await anonymous.get("/workflows", headers=headers)
        assert r.status_code == 401 and error_of(r) == ("unauthorized", "Invalid or missing API key")
    events = await audit.events("auth_failed")
    assert [e.detail["reason"] for e in events] == [reason for _, reason in tries]
    # The key itself is never written to the audit log.
    assert all(admin_key not in str(e.detail) and "af_not_a_real_key" not in str(e.detail) for e in events)


async def test_requester_cannot_approve_403_and_audited(client, actor_keys, fake, worker):
    requester = bearer(actor_keys["requester"])
    wid = (await create(client, headers=requester))["id"]
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending, headers=requester)
    assert r.status_code == 403
    [event] = await audit.events("forbidden", workflow_id=wid)
    assert event.actor == "requester" and event.detail == {"needed": ["approver", "admin"]}
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"
    row = await approvals.get(pending["approval_id"])
    assert row is not None and row.status == approvals.PENDING
    assert fake.step_prompts == []


async def test_approver_approves_plan_and_run_continues(client, actor_keys, fake, worker):
    wid = (await create(client, headers=bearer(actor_keys["requester"])))["id"]
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending, headers=bearer(actor_keys["approver"]))
    assert r.status_code == 200
    assert r.json()["status"] == "completed" and r.json()["results"] == ["result 1", "result 2"]
    [event] = await audit.events("approval_decided", workflow_id=wid)
    assert event.actor == "approver"
    assert event.detail == {"approval_id": pending["approval_id"], "decision": "approve"}
    row = await approvals.get(pending["approval_id"])
    assert row is not None and (row.status, row.decided_by) == (approvals.APPROVED, "approver")


async def test_requester_sees_only_own_workflows(client, actor_keys, fake, worker):
    owner, other = bearer(actor_keys["requester"]), bearer(actor_keys["other_requester"])
    wid = (await create(client, headers=owner))["id"]
    hidden = await client.get(f"/workflows/{wid}", headers=other)
    assert hidden.status_code == 404 and error_of(hidden) == ("not_found", "Workflow not found")
    assert (await client.get("/workflows", headers=other)).json() == []
    assert (await resume(client, wid, headers=other)).status_code == 404
    assert (await client.get(f"/workflows/{wid}", headers=owner)).json()["status"] == "awaiting approval"
    assert [w["id"] for w in (await client.get("/workflows", headers=owner)).json()] == [wid]
    # Visible to its owner, so the owner gets the real reason, not 404.
    assert (await resume(client, wid, headers=owner)).status_code == 409


async def test_approver_sees_all_workflows(client, actor_keys, fake, worker):
    first = (await create(client, "first", headers=bearer(actor_keys["requester"])))["id"]
    second = (await create(client, "second", headers=bearer(actor_keys["other_requester"])))["id"]
    approver = bearer(actor_keys["approver"])
    assert [w["id"] for w in (await client.get("/workflows", headers=approver)).json()] == [second, first]
    assert (await client.get(f"/workflows/{first}", headers=approver)).status_code == 200


async def test_old_answer_endpoint_is_gone(client, wid):
    r = await client.post(f"/workflows/{wid}/answer", json={"answer": "yes", "interrupt_id": ""})
    assert r.status_code in (404, 405)


# --- approval decisions ---


async def test_yes_runs_every_step(client, wid):
    r = await decide(client, wid, "approve")
    assert r.json()["status"] == "completed"
    assert r.json()["results"] == ["result 1", "result 2"]


async def test_no_rejects(client, wid):
    assert (await decide(client, wid, "reject")).json()["status"] == "rejected"


async def test_feedback_replans_and_waits_again(client, wid, fake):
    fake.steps = ["new step"]
    r = await decide(client, wid, "revise", "shorter please")
    assert r.json()["status"] == "awaiting approval" and r.json()["plan"] == ["new step"]
    assert "shorter please" in fake.plan_prompts[-1]


async def test_decision_after_completion_is_409(client, wid):
    pending = await pending_of(client, wid)
    await decide(client, wid, pending=pending)
    r = await decide(client, wid, pending=pending)
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "Workflow is completed, not awaiting approval")


async def test_decision_for_unknown_workflow_is_404(client, fake):
    assert (await decide(client, "nope")).status_code == 404


async def test_unknown_decision_is_422(client, wid):
    assert (await decide(client, wid, "maybe")).status_code == 422
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"


async def test_wrong_payload_hash_is_409_and_audited(client, wid, fake):
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending | {"payload_hash": "0" * 64})
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "The approval does not match what is pending; reload the workflow")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.actor == "admin" and event.detail == {"approval_id": pending["approval_id"], "reason": "stale"}
    # Nothing changed, and the refused request released its claim.
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"
    row = await approvals.get(pending["approval_id"])
    assert row is not None and row.status == approvals.PENDING
    assert fake.step_prompts == []
    assert (await decide(client, wid, pending=pending)).json()["status"] == "completed"


async def test_replayed_decision_is_409(client, wid, fake):
    pending = await pending_of(client, wid)
    assert (await decide(client, wid, pending=pending)).status_code == 200
    replay = await decide(client, wid, pending=pending)
    assert replay.status_code == 409
    assert error_of(replay) == ("conflict", "Workflow is completed, not awaiting approval")
    assert len(fake.step_prompts) == 2
    assert len(await audit.events("approval_decided", workflow_id=wid)) == 1
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.actor == "admin" and event.detail == {"approval_id": pending["approval_id"], "reason": "replayed"}


async def test_decision_on_a_workflow_with_nothing_pending_is_audited(client, fake, worker):
    fake.steps = []
    wid = (await create(client))["id"]
    r = await decide(client, wid, pending={"approval_id": "abc", "payload_hash": "0" * 64})
    assert r.status_code == 409 and error_of(r) == ("conflict", "Workflow is failed, not awaiting approval")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": "abc", "reason": "not_awaiting_approval"}


async def test_refused_approval_id_is_sanitised_in_the_audit(client, wid, fake):
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending | {"approval_id": "id%20with%3Cjunk%3E" + "z" * 100})
    assert r.status_code == 409
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": ("idwithjunk" + "z" * 100)[:64], "reason": "stale_approval_id"}


async def test_stale_approval_id_after_revise_is_409(client, wid, fake):
    old = await pending_of(client, wid)
    fake.steps = ["new step"]
    await decide(client, wid, "revise", "shorter please", pending=old)
    new = await pending_of(client, wid)
    assert new["approval_id"] != old["approval_id"]
    r = await decide(client, wid, pending=old)
    assert r.status_code == 409 and error_of(r) == ("conflict", "That approval is out of date")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": old["approval_id"], "reason": "stale_approval_id"}
    body = (await client.get(f"/workflows/{wid}")).json()
    assert (body["status"], body["plan"]) == ("awaiting approval", ["new step"])
    assert fake.step_prompts == []
    assert (await decide(client, wid, pending=new)).json()["status"] == "completed"


async def test_expired_approval_is_409_then_resume_denies(client, fake, monkeypatch, worker):
    monkeypatch.setattr("autoflow.approvals.APPROVAL_TTL_SECONDS", -1)
    wid = (await create(client))["id"]
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending)
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "That approval has expired; resume the workflow to close it")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail["reason"] == "expired"
    row = await approvals.get(pending["approval_id"])
    assert row is not None and row.status == approvals.EXPIRED
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"
    r = await resume(client, wid)
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert fake.step_prompts == []


async def test_decided_but_not_resumed_can_be_resumed(client, wid, fake):
    pending = await pending_of(client, wid)
    await approvals.decide(pending["approval_id"], wid, "approve", pending["payload_hash"], "alice")
    # The decision stands but nothing resumed the graph (a crash between the two).
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"
    again = await decide(client, wid, pending=pending)
    assert again.status_code == 409 and error_of(again) == ("conflict", "That approval was already decided")
    assert [e.detail["reason"] for e in await audit.events("approval_refused", workflow_id=wid)] == ["not_pending"]
    r = await resume(client, wid)
    assert r.status_code == 200
    assert r.json()["status"] == "completed" and r.json()["results"] == ["result 1", "result 2"]
    assert (await decide(client, wid, pending=pending)).status_code == 409
    assert len(fake.step_prompts) == 2


async def test_two_approvers_deciding_at_once_one_gets_409(client, actor_keys, wid, fake):
    pending = await pending_of(client, wid)
    first, second = await asyncio.gather(
        decide(client, wid, pending=pending, headers=bearer(actor_keys["approver"])),
        decide(client, wid, pending=pending, headers=bearer(actor_keys["admin"])),
    )
    assert sorted([first.status_code, second.status_code]) == [200, 409]
    assert len(fake.step_prompts) == 2
    assert len(await audit.events("approval_decided", workflow_id=wid)) == 1


async def test_llm_error_mid_execution_is_reported(client, wid, fake):
    fake.fail_on_step = RuntimeError
    r = await decide(client, wid)
    assert r.status_code == 200
    assert r.json()["status"] == "stopped" and r.json()["error"] == "Run stopped (RuntimeError); resume to retry"


async def test_failed_workflow_reports_error_and_cannot_be_resumed(client, wid, fake):
    fake.replies = [AIMessage("   ")]
    r = await decide(client, wid)
    assert r.status_code == 200
    assert r.json()["status"] == "failed" and r.json()["error"] == "Step 1 produced an empty result"
    assert (await client.get(f"/workflows/{wid}")).json()["error"] == "Step 1 produced an empty result"
    resumed = await client.post(f"/workflows/{wid}/resume")
    assert resumed.status_code == 409


async def test_list_newest_first_with_status(client, fake, worker):
    first = (await create(client, "first"))["id"]
    second = (await create(client, "second"))["id"]
    await decide(client, first)
    rows = (await client.get("/workflows")).json()
    assert [(w["id"], w["status"]) for w in rows] == [(second, "awaiting approval"), (first, "completed")]


async def approve_and_hold(client, wid, fake, monkeypatch) -> tuple[asyncio.Task, asyncio.Event, dict]:
    started, release = asyncio.Event(), asyncio.Event()
    real_ainvoke = fake.ainvoke
    pending = await pending_of(client, wid)

    async def slow_ainvoke(prompt):
        started.set()
        await release.wait()
        return await real_ainvoke(prompt)

    monkeypatch.setattr(fake, "ainvoke", slow_ainvoke)
    first = asyncio.create_task(decide(client, wid, pending=pending))
    await asyncio.wait_for(started.wait(), 5)
    return first, release, pending


async def test_second_decision_while_running_is_409(client, wid, fake, monkeypatch):
    first, release, pending = await approve_and_hold(client, wid, fake, monkeypatch)
    second = await decide(client, wid, pending=pending)
    release.set()
    assert second.status_code == 409
    assert error_of(second) == ("conflict", "Workflow is running, not awaiting approval")
    assert (await first).json()["status"] == "completed"
    assert len(fake.step_prompts) == 2


async def test_running_workflow_reads_as_running(client, wid, fake, monkeypatch):
    first, release, _ = await approve_and_hold(client, wid, fake, monkeypatch)
    one = (await client.get(f"/workflows/{wid}")).json()["status"]
    listed = (await client.get("/workflows")).json()[0]["status"]
    release.set()
    assert (one, listed) == ("running", "running")
    assert (await first).json()["status"] == "completed"


def save_then_answer(fake, answer="saved"):
    fake.steps = ["save it"]
    save_call = {"name": "save", "args": {"text": "x"}, "id": "1", "type": "tool_call"}
    fake.replies = [AIMessage("", tool_calls=[save_call]), AIMessage(answer)]


async def test_tool_approval_round_trip(client, fake, fake_tools, worker):
    save_then_answer(fake)
    body = await create(client)
    assert body["pending"]["kind"] == "plan"
    body = (await decide(client, body["id"])).json()
    assert body["status"] == "awaiting approval"
    pending = body["pending"]
    assert {k: v for k, v in pending.items() if k not in ("approval_id", "payload_hash")} == {
        "kind": "tool",
        "tool_calls": [{"name": "save", "args": {"text": "x"}, "why": "writes or changes data"}],
    }
    assert pending["approval_id"] and pending["payload_hash"]
    body = (await decide(client, body["id"])).json()
    assert body["status"] == "completed" and body["pending"] is None
    assert fake_tools == [("save", {"text": "x"})]


async def test_plan_decision_replayed_on_a_tool_approval_is_409(client, fake, fake_tools, worker):
    save_then_answer(fake)
    body = await create(client)
    plan_pending = body["pending"]
    body = (await decide(client, body["id"], pending=plan_pending)).json()
    assert body["pending"]["kind"] == "tool" and body["pending"]["approval_id"] != plan_pending["approval_id"]
    # A retried approve meant for the plan must not approve the save it never showed.
    r = await decide(client, body["id"], pending=plan_pending)
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "That approval is out of date")
    assert fake_tools == []


async def test_revise_on_a_tool_approval_is_422(client, fake, fake_tools, worker):
    save_then_answer(fake)
    wid = (await create(client))["id"]
    await decide(client, wid)
    r = await decide(client, wid, "revise", "save y instead")
    assert r.status_code == 422
    body = (await client.get(f"/workflows/{wid}")).json()
    assert body["status"] == "awaiting approval" and body["pending"]["kind"] == "tool"
    assert fake_tools == []
    assert (await decide(client, wid)).json()["status"] == "completed"


# --- resume ---


async def test_resume_after_execute_failure_completes(client, wid, fake):
    fake.fail_on_step = RuntimeError
    assert (await decide(client, wid)).json()["status"] == "stopped"
    fake.fail_on_step = None
    r = await resume(client, wid)
    assert r.status_code == 200
    assert r.json()["status"] == "completed"
    assert len(r.json()["results"]) == 2


async def test_resume_after_planner_failure_returns_the_plan(client, fake, worker):
    fake.steps = None
    body = await create(client)
    assert body["status"] == "stopped"
    fake.steps = ["research the market", "write the memo"]
    r = await resume(client, body["id"])
    assert r.status_code == 200
    assert r.json()["status"] == "awaiting approval"
    assert r.json()["plan"] == ["research the market", "write the memo"]
    assert r.json()["interrupt_id"]


async def test_resume_unknown_workflow_is_404(client, fake):
    r = await resume(client, "nope")
    assert r.status_code == 404 and error_of(r) == ("not_found", "Workflow not found")


async def test_resume_when_not_stopped_is_409(client, fake, worker):
    waiting = (await create(client))["id"]
    done = (await create(client))["id"]
    await decide(client, done)
    calls_before = len(fake.step_prompts)
    r = await resume(client, waiting)
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "Workflow is awaiting approval, not stopped")
    r = await resume(client, done)
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "Workflow is completed, not stopped")
    assert len(fake.step_prompts) == calls_before


async def test_resume_while_running_is_409(client, wid, fake, monkeypatch):
    fake.fail_on_step = RuntimeError
    await decide(client, wid)
    fake.fail_on_step = None
    started, release = asyncio.Event(), asyncio.Event()
    real_ainvoke = fake.ainvoke

    async def slow_ainvoke(prompt):
        started.set()
        await release.wait()
        return await real_ainvoke(prompt)

    monkeypatch.setattr(fake, "ainvoke", slow_ainvoke)
    first = asyncio.create_task(resume(client, wid))
    await asyncio.wait_for(started.wait(), 5)
    second = await resume(client, wid)
    release.set()
    assert second.status_code == 409
    assert error_of(second) == ("conflict", "Workflow is running, not stopped")
    assert (await first).json()["status"] == "completed"
    assert len(fake.step_prompts) == 2


async def test_resume_that_fails_again_is_reported_and_stays_resumable(client, wid, fake):
    fake.fail_on_step = RuntimeError
    await decide(client, wid)
    r = await resume(client, wid)
    assert r.status_code == 200
    assert r.json()["status"] == "stopped" and r.json()["error"] == "Run stopped (RuntimeError); resume to retry"
    fake.fail_on_step = None
    assert (await resume(client, wid)).json()["status"] == "completed"


# --- reconciliation ---


async def needs_reconciliation(client, fake, ledger_tools) -> dict:
    save_then_answer(fake, "done")
    body = await create(client)
    body = (await decide(client, body["id"])).json()  # approve the plan
    body = (await decide(client, body["id"])).json()  # approve the write
    assert (body["status"], body["error"]) == ("stopped", "Run stopped (RuntimeError); resume to retry")
    assert ledger_tools.calls == [("save", {"text": "x"})]
    return (await resume(client, body["id"])).json()


async def test_resume_after_an_interrupted_write_asks_for_reconciliation(client, fake, ledger_tools, finish_fails_once, worker):
    body = await needs_reconciliation(client, fake, ledger_tools)
    assert body["status"] == "needs reconciliation"
    assert body["pending"] == {"kind": "reconcile", "calls": [{"tool": "save", "args": {"text": "x"}}]}
    listed = (await client.get("/workflows")).json()[0]["status"]
    assert listed == "needs reconciliation"
    assert (await resume(client, body["id"])).status_code == 409

    body = (await reconcile(client, body["id"], "skip", body["interrupt_id"])).json()
    assert body["status"] == "completed" and body["results"] == ["done"]
    assert ledger_tools.calls == [("save", {"text": "x"})]


async def test_reconcile_requires_approver(client, actor_keys, fake, ledger_tools, finish_fails_once, worker):
    body = await needs_reconciliation(client, fake, ledger_tools)
    r = await reconcile(client, body["id"], "skip", body["interrupt_id"], headers=bearer(actor_keys["requester"]))
    assert r.status_code == 403
    [event] = await audit.events("forbidden", workflow_id=body["id"])
    assert event.actor == "requester" and event.detail == {"needed": ["approver", "admin"]}
    assert (await client.get(f"/workflows/{body['id']}")).json()["status"] == "needs reconciliation"
    r = await reconcile(client, body["id"], "skip", body["interrupt_id"], headers=bearer(actor_keys["approver"]))
    assert r.json()["status"] == "completed"


async def test_reconcile_with_stale_interrupt_id_is_409(client, fake, ledger_tools, finish_fails_once, worker):
    body = await needs_reconciliation(client, fake, ledger_tools)
    r = await reconcile(client, body["id"], "skip", "an-old-interrupt")
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "That approval is out of date; reload the workflow")
    assert (await client.get(f"/workflows/{body['id']}")).json()["status"] == "needs reconciliation"
    assert ledger_tools.calls == [("save", {"text": "x"})]


async def test_reconcile_audits_only_the_decision_word(client, fake, ledger_tools, finish_fails_once, worker):
    body = await needs_reconciliation(client, fake, ledger_tools)
    r = await reconcile(client, body["id"], "done saved with the secret code 1234", body["interrupt_id"])
    assert r.json()["status"] == "completed"
    [event] = await audit.events("reconcile_decided", workflow_id=body["id"])
    assert event.actor == "admin" and event.detail == {"decision": "done"}


async def test_blank_reconcile_answer_is_422(client, wid):
    assert (await reconcile(client, wid, " ")).status_code == 422


async def test_reconcile_when_not_needed_is_409(client, wid):
    r = await reconcile(client, wid, "skip")
    assert r.status_code == 409
    assert error_of(r) == ("conflict", "Workflow is awaiting approval, not needs reconciliation")
