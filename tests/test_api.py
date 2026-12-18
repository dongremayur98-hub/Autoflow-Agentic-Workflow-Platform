import asyncio

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage
from sqlalchemy import text

from autoflow import approvals, audit, execution, service, workflows
from autoflow.api import app
from autoflow.api.deps import get_graph
from autoflow.db import engine
from autoflow.graph import config_for, run_graph
from autoflow.state import WorkflowState

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def empty_workflows(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, audit_events CASCADE"))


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


async def cancel(client, wid, headers=None):
    return await client.post(f"/workflows/{wid}/cancel", headers=headers)


async def accepted(r, client, wid, headers=None) -> dict:
    assert r.status_code == 202, r.text
    assert r.json()["status"] in ("queued", "running")
    return await settle(client, wid, headers=headers)


async def decided(client, wid, decision="approve", feedback="", pending=None, headers=None) -> dict:
    return await accepted(await decide(client, wid, decision, feedback, pending, headers), client, wid, headers)


async def resumed(client, wid, headers=None) -> dict:
    return await accepted(await resume(client, wid, headers), client, wid, headers)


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


async def test_lifespan_closes_tools_and_db_even_when_the_worker_fails(monkeypatch):
    import autoflow.api
    import autoflow.config
    from autoflow import worker as worker_module

    closed = []

    async def nothing(*args, **kwargs):
        return None

    async def failing_worker(graph, owner_prefix, stop):
        raise RuntimeError("worker crashed")

    async def close_tools():
        closed.append("tools")

    async def close_db():
        closed.append("db")

    monkeypatch.setattr(autoflow.config, "RUN_EMBEDDED_WORKER", True)
    monkeypatch.setattr(autoflow.api, "init_db", nothing)
    monkeypatch.setattr(autoflow.api, "build_graph", lambda saver: "graph")
    monkeypatch.setattr(autoflow.api, "connect_tools", nothing)
    monkeypatch.setattr(autoflow.api, "close_tools", close_tools)
    monkeypatch.setattr(autoflow.api, "close_db", close_db)
    monkeypatch.setattr(worker_module, "run_forever", failing_worker)
    previous = getattr(app.state, "graph", None)
    try:
        with pytest.raises(RuntimeError, match="worker crashed"):
            async with autoflow.api.lifespan(app):
                pass
    finally:
        app.state.graph = previous
    assert closed == ["tools", "db"]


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
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM workflows WHERE id = 'graph-only'"))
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


async def test_list_status_must_be_a_stored_status(client, fake):
    r = await client.get("/workflows", params={"status": "stoped"})
    assert r.status_code == 422 and error_of(r)[0] == "invalid_request"
    assert (await client.get("/workflows", params={"status": "needs reconciliation"})).status_code == 200


async def test_run_stopped_text_only_on_stopped_rows(client, fake):
    wid = (await client.post("/workflows", json={"request": "do x"})).json()["id"]
    assert await workflows.transition(wid, (workflows.QUEUED,), status=workflows.FAILED, error_code="NoState")
    assert (await client.get(f"/workflows/{wid}")).json()["error"] is None
    assert await workflows.transition(wid, (workflows.FAILED,), status=workflows.STOPPED)
    assert (await client.get(f"/workflows/{wid}")).json()["error"] == "Run stopped (NoState); resume to retry"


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
    body = await decided(client, wid, pending=pending, headers=bearer(actor_keys["approver"]))
    assert body["status"] == "completed" and body["results"] == ["result 1", "result 2"]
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


async def test_approve_enqueues_and_a_worker_finishes_the_step(client, wid, fake):
    r = await decide(client, wid, "approve")
    assert r.status_code == 202
    # The worker may finish between the row read and the checkpoint read, so pending can already be gone.
    assert r.json()["pending"] is None or r.json()["pending"]["kind"] == "plan"
    body = await settle(client, wid)
    assert body["status"] == "completed"
    assert body["results"] == ["result 1", "result 2"] and body["pending"] is None


async def test_no_rejects(client, wid):
    assert (await decided(client, wid, "reject"))["status"] == "rejected"


async def test_feedback_replans_and_waits_again(client, wid, fake):
    fake.steps = ["new step"]
    body = await decided(client, wid, "revise", "shorter please")
    assert body["status"] == "awaiting approval" and body["plan"] == ["new step"]
    assert "shorter please" in fake.plan_prompts[-1]


async def test_decision_after_completion_is_409(client, wid):
    pending = await pending_of(client, wid)
    await decided(client, wid, pending=pending)
    r = await decide(client, wid, pending=pending)
    assert r.status_code == 409
    assert error_of(r) == ("not_awaiting_approval", "Workflow is completed, not awaiting approval")


async def test_decision_for_unknown_workflow_is_404(client, fake):
    assert (await decide(client, "nope")).status_code == 404


async def test_unknown_decision_is_422(client, wid):
    assert (await decide(client, wid, "maybe")).status_code == 422
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"


async def test_wrong_payload_hash_is_409_and_audited(client, wid, fake):
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending | {"payload_hash": "0" * 64})
    assert r.status_code == 409
    assert error_of(r) == ("approval_stale", "The approval does not match what is pending; reload the workflow")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.actor == "admin" and event.detail == {"approval_id": pending["approval_id"], "reason": "stale"}
    # Nothing changed and nothing was queued.
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"
    row = await approvals.get(pending["approval_id"])
    assert row is not None and row.status == approvals.PENDING
    assert fake.step_prompts == []
    assert (await decided(client, wid, pending=pending))["status"] == "completed"


async def test_replayed_decision_is_409(client, wid, fake):
    pending = await pending_of(client, wid)
    await decided(client, wid, pending=pending)
    replay = await decide(client, wid, pending=pending)
    assert replay.status_code == 409
    assert error_of(replay) == ("not_awaiting_approval", "Workflow is completed, not awaiting approval")
    assert len(fake.step_prompts) == 2
    assert len(await audit.events("approval_decided", workflow_id=wid)) == 1
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.actor == "admin" and event.detail == {"approval_id": pending["approval_id"], "reason": "replayed"}


async def test_decision_on_a_workflow_with_nothing_pending_is_audited(client, fake, worker):
    fake.steps = []
    wid = (await create(client))["id"]
    r = await decide(client, wid, pending={"approval_id": "abc", "payload_hash": "0" * 64})
    assert r.status_code == 409 and error_of(r) == ("not_awaiting_approval", "Workflow is failed, not awaiting approval")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": "abc", "reason": "not_awaiting_approval"}


async def test_refused_approval_id_is_sanitised_in_the_audit(client, wid, fake):
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending | {"approval_id": "id%20with%3Cjunk%3E" + "z" * 100})
    assert r.status_code == 409
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": ("idwithjunk" + "z" * 100)[:64], "reason": "stale_approval_id"}


async def test_stale_approval_id_is_409(client, wid, fake):
    old = await pending_of(client, wid)
    fake.steps = ["new step"]
    await decided(client, wid, "revise", "shorter please", pending=old)
    new = await pending_of(client, wid)
    assert new["approval_id"] != old["approval_id"]
    r = await decide(client, wid, pending=old)
    assert r.status_code == 409 and error_of(r) == ("stale_approval_id", "That approval is out of date")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": old["approval_id"], "reason": "stale_approval_id"}
    body = (await client.get(f"/workflows/{wid}")).json()
    assert (body["status"], body["plan"]) == ("awaiting approval", ["new step"])
    assert fake.step_prompts == []
    assert (await decided(client, wid, pending=new))["status"] == "completed"


async def test_expired_approval_is_resumed_as_a_denial(client, fake, monkeypatch, worker):
    monkeypatch.setattr("autoflow.approvals.APPROVAL_TTL_SECONDS", -1)
    wid = (await create(client))["id"]
    pending = await pending_of(client, wid)
    r = await decide(client, wid, pending=pending)
    assert r.status_code == 409
    assert error_of(r) == ("approval_expired", "That approval has expired; resume the workflow to close it")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail["reason"] == "expired"
    row = await approvals.get(pending["approval_id"])
    assert row is not None and row.status == approvals.EXPIRED
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "awaiting approval"
    assert (await resumed(client, wid))["status"] == "rejected"
    assert fake.step_prompts == []


async def test_resume_stopped_workflow_and_resume_after_a_lost_decision(client, fake, worker):
    fake.steps = None
    stopped = (await create(client))["id"]
    assert (await client.get(f"/workflows/{stopped}")).json()["status"] == "stopped"
    fake.steps = ["research the market", "write the memo"]
    assert (await resumed(client, stopped))["status"] == "awaiting approval"

    pending = await pending_of(client, stopped)
    await approvals.decide(pending["approval_id"], stopped, "approve", pending["payload_hash"], "alice")
    # The decision stands but nothing queued the workflow (a crash between the two).
    assert (await client.get(f"/workflows/{stopped}")).json()["status"] == "awaiting approval"
    again = await decide(client, stopped, pending=pending)
    assert again.status_code == 409 and error_of(again) == ("approval_not_pending", "That approval was already decided")
    assert [e.detail["reason"] for e in await audit.events("approval_refused", workflow_id=stopped)] == ["not_pending"]
    body = await resumed(client, stopped)
    assert body["status"] == "completed" and body["results"] == ["result 1", "result 2"]
    assert (await decide(client, stopped, pending=pending)).status_code == 409
    assert len(fake.step_prompts) == 2


async def test_two_approvers_at_once_one_wins_one_409(client, actor_keys, wid, fake):
    pending = await pending_of(client, wid)
    first, second = await asyncio.gather(
        decide(client, wid, pending=pending, headers=bearer(actor_keys["approver"])),
        decide(client, wid, pending=pending, headers=bearer(actor_keys["admin"])),
    )
    assert sorted([first.status_code, second.status_code]) == [202, 409]
    loser = first if first.status_code == 409 else second
    assert error_of(loser)[0] in ("approval_not_pending", "not_awaiting_approval")
    assert len(await audit.events("approval_refused", workflow_id=wid)) == 1
    assert (await settle(client, wid))["status"] == "completed"
    assert len(fake.step_prompts) == 2
    assert len(await audit.events("approval_decided", workflow_id=wid)) == 1


async def test_llm_error_mid_execution_is_reported(client, wid, fake):
    fake.fail_on_step = RuntimeError
    body = await decided(client, wid)
    assert body["status"] == "stopped" and body["error"] == "Run stopped (RuntimeError); resume to retry"


async def test_failed_workflow_reports_error_and_cannot_be_resumed(client, wid, fake):
    fake.replies = [AIMessage("   ")]
    body = await decided(client, wid)
    assert body["status"] == "failed" and body["error"] == "Step 1 produced an empty result"
    assert (await client.get(f"/workflows/{wid}")).json()["error"] == "Step 1 produced an empty result"
    resumed_failed = await resume(client, wid)
    assert resumed_failed.status_code == 409
    assert error_of(resumed_failed) == ("not_stopped", "Workflow is failed, not stopped")


async def test_list_newest_first_with_status(client, fake, worker):
    first = (await create(client, "first"))["id"]
    second = (await create(client, "second"))["id"]
    await decided(client, first)
    rows = (await client.get("/workflows")).json()
    assert [(w["id"], w["status"]) for w in rows] == [(second, "awaiting approval"), (first, "completed")]


def hold_steps(fake, monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    # The worker blocks inside the first step call until the test releases it.
    started, release = asyncio.Event(), asyncio.Event()
    real_ainvoke = fake.ainvoke

    async def slow_ainvoke(prompt):
        started.set()
        await release.wait()
        return await real_ainvoke(prompt)

    monkeypatch.setattr(fake, "ainvoke", slow_ainvoke)
    return started, release


async def test_decision_on_a_running_workflow_is_409_and_audited(client, wid, fake, monkeypatch):
    started, release = hold_steps(fake, monkeypatch)
    pending = await pending_of(client, wid)
    try:
        assert (await decide(client, wid, pending=pending)).status_code == 202
        await asyncio.wait_for(started.wait(), 5)
        second = await decide(client, wid, pending=pending)
    finally:
        release.set()
    assert second.status_code == 409
    assert error_of(second) == ("not_awaiting_approval", "Workflow is running, not awaiting approval")
    [event] = await audit.events("approval_refused", workflow_id=wid)
    assert event.detail == {"approval_id": pending["approval_id"], "reason": "replayed"}
    assert (await settle(client, wid))["status"] == "completed"
    assert len(fake.step_prompts) == 2
    assert len(await audit.events("approval_decided", workflow_id=wid)) == 1


async def test_running_workflow_reads_as_running(client, wid, fake, monkeypatch):
    started, release = hold_steps(fake, monkeypatch)
    try:
        await decide(client, wid)
        await asyncio.wait_for(started.wait(), 5)
        one = (await client.get(f"/workflows/{wid}")).json()["status"]
        listed = (await client.get("/workflows")).json()[0]["status"]
    finally:
        release.set()
    assert (one, listed) == ("running", "running")
    assert (await settle(client, wid))["status"] == "completed"


def save_then_answer(fake, answer="saved"):
    fake.steps = ["save it"]
    save_call = {"name": "save", "args": {"text": "x"}, "id": "1", "type": "tool_call"}
    fake.replies = [AIMessage("", tool_calls=[save_call]), AIMessage(answer)]


async def test_tool_approval_round_trip(client, fake, fake_tools, worker):
    save_then_answer(fake)
    body = await create(client)
    assert body["pending"]["kind"] == "plan"
    body = await decided(client, body["id"])
    assert body["status"] == "awaiting approval"
    pending = body["pending"]
    assert {k: v for k, v in pending.items() if k not in ("approval_id", "payload_hash")} == {
        "kind": "tool",
        "tool_calls": [{"name": "save", "args": {"text": "x"}, "why": "writes or changes data"}],
    }
    assert pending["approval_id"] and pending["payload_hash"]
    body = await decided(client, body["id"])
    assert body["status"] == "completed" and body["pending"] is None
    assert fake_tools == [("save", {"text": "x"})]


async def test_plan_decision_replayed_on_a_tool_approval_is_409(client, fake, fake_tools, worker):
    save_then_answer(fake)
    body = await create(client)
    plan_pending = body["pending"]
    body = await decided(client, body["id"], pending=plan_pending)
    assert body["pending"]["kind"] == "tool" and body["pending"]["approval_id"] != plan_pending["approval_id"]
    # A retried approve meant for the plan must not approve the save it never showed.
    r = await decide(client, body["id"], pending=plan_pending)
    assert r.status_code == 409
    assert error_of(r) == ("stale_approval_id", "That approval is out of date")
    assert fake_tools == []


async def test_revise_a_tool_approval_is_422(client, fake, fake_tools, worker):
    save_then_answer(fake)
    wid = (await create(client))["id"]
    await decided(client, wid)
    r = await decide(client, wid, "revise", "save y instead")
    assert r.status_code == 422
    assert error_of(r) == ("tool_approval_not_revisable", "A tool approval can be approved or rejected, not revised")
    body = (await client.get(f"/workflows/{wid}")).json()
    assert body["status"] == "awaiting approval" and body["pending"]["kind"] == "tool"
    assert fake_tools == []
    assert (await decided(client, wid))["status"] == "completed"


# --- resume ---


async def test_resume_after_execute_failure_completes(client, wid, fake):
    fake.fail_on_step = RuntimeError
    assert (await decided(client, wid))["status"] == "stopped"
    fake.fail_on_step = None
    body = await resumed(client, wid)
    assert body["status"] == "completed"
    assert len(body["results"]) == 2


async def test_resume_after_planner_failure_returns_the_plan(client, fake, worker):
    fake.steps = None
    body = await create(client)
    assert body["status"] == "stopped"
    fake.steps = ["research the market", "write the memo"]
    body = await resumed(client, body["id"])
    assert body["status"] == "awaiting approval"
    assert body["plan"] == ["research the market", "write the memo"]
    assert body["interrupt_id"]


async def test_resume_unknown_workflow_is_404(client, fake):
    r = await resume(client, "nope")
    assert r.status_code == 404 and error_of(r) == ("not_found", "Workflow not found")


async def test_resume_when_not_stopped_is_409(client, fake, worker):
    waiting = (await create(client))["id"]
    done = (await create(client))["id"]
    await decided(client, done)
    calls_before = len(fake.step_prompts)
    r = await resume(client, waiting)
    assert r.status_code == 409
    assert error_of(r) == ("not_stopped", "Workflow is awaiting approval, not stopped")
    r = await resume(client, done)
    assert r.status_code == 409
    assert error_of(r) == ("not_stopped", "Workflow is completed, not stopped")
    assert len(fake.step_prompts) == calls_before


async def test_resume_when_running_is_409(client, wid, fake, monkeypatch):
    fake.fail_on_step = RuntimeError
    await decided(client, wid)
    fake.fail_on_step = None
    started, release = hold_steps(fake, monkeypatch)
    try:
        assert (await resume(client, wid)).status_code == 202
        await asyncio.wait_for(started.wait(), 5)
        second = await resume(client, wid)
    finally:
        release.set()
    assert second.status_code == 409
    assert error_of(second) == ("not_stopped", "Workflow is running, not stopped")
    assert (await settle(client, wid))["status"] == "completed"
    assert len(fake.step_prompts) == 2


async def test_resume_that_fails_again_is_reported_and_stays_resumable(client, wid, fake):
    fake.fail_on_step = RuntimeError
    await decided(client, wid)
    body = await resumed(client, wid)
    assert body["status"] == "stopped" and body["error"] == "Run stopped (RuntimeError); resume to retry"
    fake.fail_on_step = None
    assert (await resumed(client, wid))["status"] == "completed"


# --- cancel ---


async def test_cancel_queued_and_awaiting_workflows(client, fake, worker):
    awaiting = (await create(client))["id"]
    r = await cancel(client, awaiting)
    assert r.status_code == 202 and r.json()["status"] == "cancelled"
    [event] = await audit.events("workflow_cancelled", workflow_id=awaiting)
    assert event.actor == "admin"
    pending = await pending_of(client, awaiting)
    refused = await decide(client, awaiting, pending=pending)
    assert refused.status_code == 409 and error_of(refused)[0] == "not_awaiting_approval"
    again = await cancel(client, awaiting)
    assert again.status_code == 409
    assert error_of(again) == ("not_cancellable", "Workflow is cancelled and can't be cancelled")
    assert fake.step_prompts == []


async def test_cancel_a_queued_workflow(client, fake):
    wid = (await client.post("/workflows", json={"request": "do x"})).json()["id"]
    r = await cancel(client, wid)
    assert r.status_code == 202 and r.json()["status"] == "cancelled"


async def test_cancel_running_is_409(client, wid, fake, monkeypatch):
    started, release = hold_steps(fake, monkeypatch)
    try:
        await decide(client, wid)
        await asyncio.wait_for(started.wait(), 5)
        r = await cancel(client, wid)
    finally:
        release.set()
    assert r.status_code == 409
    assert error_of(r) == ("not_cancellable", "Workflow is running and can't be cancelled")
    assert (await settle(client, wid))["status"] == "completed"


async def test_cancelled_workflow_is_never_claimed(client, app_graph, fake, monkeypatch):
    import autoflow.config
    from autoflow import worker as worker_module

    wid = (await client.post("/workflows", json={"request": "do x"})).json()["id"]
    assert (await cancel(client, wid)).status_code == 202
    monkeypatch.setattr(autoflow.config, "WORKER_POLL_SECONDS", 0.05)
    stop = asyncio.Event()
    loops = asyncio.create_task(worker_module.run_forever(app_graph, "cancel-test", stop))
    await asyncio.sleep(0.3)
    stop.set()
    await loops
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "cancelled"
    assert fake.plan_prompts == []


async def test_requester_cannot_cancel_someone_elses_workflow_404(client, actor_keys, fake):
    owner, other = bearer(actor_keys["requester"]), bearer(actor_keys["other_requester"])
    wid = (await client.post("/workflows", json={"request": "do x"}, headers=owner)).json()["id"]
    r = await cancel(client, wid, headers=other)
    assert r.status_code == 404 and error_of(r) == ("not_found", "Workflow not found")
    assert (await client.get(f"/workflows/{wid}")).json()["status"] == "queued"
    assert await audit.events("workflow_cancelled") == []
    assert (await cancel(client, wid, headers=owner)).status_code == 202


# --- reconciliation ---


async def needs_reconciliation(client, fake, ledger_tools) -> dict:
    save_then_answer(fake, "done")
    body = await create(client)
    body = await decided(client, body["id"])  # approve the plan
    body = await decided(client, body["id"])  # approve the write
    assert (body["status"], body["error"]) == ("stopped", "Run stopped (RuntimeError); resume to retry")
    assert ledger_tools.calls == [("save", {"text": "x"})]
    return await resumed(client, body["id"])


async def test_resume_after_an_interrupted_write_asks_for_reconciliation(client, fake, ledger_tools, finish_fails_once, worker):
    body = await needs_reconciliation(client, fake, ledger_tools)
    assert body["status"] == "needs reconciliation"
    assert body["pending"] == {"kind": "reconcile", "calls": [{"tool": "save", "args": {"text": "x"}}]}
    listed = (await client.get("/workflows")).json()[0]["status"]
    assert listed == "needs reconciliation"
    assert (await resume(client, body["id"])).status_code == 409

    r = await reconcile(client, body["id"], "skip", body["interrupt_id"])
    body = await accepted(r, client, body["id"])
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
    assert (await accepted(r, client, body["id"]))["status"] == "completed"


async def test_reconcile_with_a_stale_interrupt_id_is_409(client, fake, ledger_tools, finish_fails_once, worker):
    body = await needs_reconciliation(client, fake, ledger_tools)
    r = await reconcile(client, body["id"], "skip", "an-old-interrupt")
    assert r.status_code == 409
    assert error_of(r) == ("stale_interrupt_id", "That approval is out of date; reload the workflow")
    assert (await client.get(f"/workflows/{body['id']}")).json()["status"] == "needs reconciliation"
    assert ledger_tools.calls == [("save", {"text": "x"})]
    assert await audit.events("reconcile_decided", workflow_id=body["id"]) == []


async def test_reconcile_enqueues_with_the_answer_and_audits_only_the_word(
    client, fake, ledger_tools, finish_fails_once, worker, monkeypatch
):
    body = await needs_reconciliation(client, fake, ledger_tools)
    queued = []
    real_enqueue = workflows.enqueue

    async def spy(workflow_id, allowed_from, resume_value=None, expected_attempt=None):
        queued.append((workflow_id, allowed_from, resume_value, expected_attempt))
        return await real_enqueue(workflow_id, allowed_from, resume_value, expected_attempt)

    monkeypatch.setattr(workflows, "enqueue", spy)
    answer = "done saved with the secret code 1234"
    row = await workflows.get(body["id"])
    assert row is not None
    r = await reconcile(client, body["id"], answer, body["interrupt_id"])
    assert (await accepted(r, client, body["id"]))["status"] == "completed"
    assert queued == [(body["id"], ("needs reconciliation",), answer, row.run_attempt)]
    [event] = await audit.events("reconcile_decided", workflow_id=body["id"])
    assert event.actor == "admin" and event.detail == {"decision": "done"}


async def test_reconcile_answer_for_a_prompt_that_was_replaced_meanwhile_is_409(
    client, app_graph, fake, ledger_tools, worker, monkeypatch
):
    # Every slow_save times out, so each run of it pauses on a new reconcile prompt.
    monkeypatch.setattr(execution, "TOOL_TIMEOUT_SECONDS", 0.05)
    fake.steps = ["save it"]
    call = {"name": "slow_save", "args": {"text": "x"}, "id": "1", "type": "tool_call"}
    fake.replies = [AIMessage("", tool_calls=[call]), AIMessage("done")]
    wid = (await create(client))["id"]
    await decided(client, wid)
    first = await decided(client, wid)
    assert first["status"] == "needs reconciliation" and first["pending"]["kind"] == "reconcile"
    real_pending = service.pending_interrupt
    replaced = []

    async def pending_then_another_answer_runs(graph, workflow_id):
        seen = await real_pending(graph, workflow_id)
        if not replaced:
            # Between this request's checks and its enqueue: another answer is queued and run to a new prompt.
            before = await workflows.get(workflow_id)
            assert before is not None
            assert await workflows.enqueue(workflow_id, (workflows.RECONCILE,), "retry")
            for _ in range(200):
                now = await workflows.get(workflow_id)
                if now and now.status == workflows.RECONCILE and now.run_attempt > before.run_attempt:
                    break
                await asyncio.sleep(0.05)
            replaced.append(await real_pending(graph, workflow_id))
        return seen

    monkeypatch.setattr(service, "pending_interrupt", pending_then_another_answer_runs)
    r = await reconcile(client, wid, "retry", first["interrupt_id"])
    assert r.status_code == 409
    assert error_of(r) == ("stale_interrupt_id", "That approval is out of date; reload the workflow")
    [(_, new_interrupt)] = replaced
    assert new_interrupt != first["interrupt_id"]
    body = await settle(client, wid)
    assert (body["status"], body["interrupt_id"]) == ("needs reconciliation", new_interrupt)
    assert ledger_tools.invocations["slow_save"] == 2
    assert await audit.events("reconcile_decided", workflow_id=wid) == []


async def test_blank_reconcile_answer_is_422(client, wid):
    assert (await reconcile(client, wid, " ")).status_code == 422


async def test_reconcile_when_not_needed_is_409(client, wid):
    r = await reconcile(client, wid, "skip")
    assert r.status_code == 409
    assert error_of(r) == ("not_awaiting_reconciliation", "Workflow is awaiting approval, not needs reconciliation")
