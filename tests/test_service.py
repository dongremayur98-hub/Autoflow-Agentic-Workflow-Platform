import asyncio

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import text

import autoflow.config
from autoflow import approvals, audit, service, worker, workflows
from autoflow.db import engine
from autoflow.graph import config_for
from autoflow.state import Plan
from autoflow.workflows import Fence

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, actors, audit_events, tool_executions, approvals CASCADE"))
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM checkpoint_writes"))
        await conn.execute(text("DELETE FROM checkpoint_blobs"))
        await conn.execute(text("DELETE FROM checkpoints"))


async def queued(workflow_id="w1", request="do it", ttl: float = 30):
    await workflows.create(workflow_id, request)
    claim = await workflows.claim(workflow_id, "worker-1", ttl, (workflows.QUEUED,))
    assert claim is not None
    return claim


async def row(workflow_id="w1"):
    found = await workflows.get(workflow_id)
    assert found is not None
    return found


def slow_planner(fake, seconds, started):
    class SlowPlanner:
        async def ainvoke(self, prompt):
            started.append(1)
            await asyncio.sleep(seconds)
            return Plan(steps=fake.steps)

    fake.with_structured_output = lambda schema, **kw: SlowPlanner()


async def test_new_workflow_runs_to_the_approval_pause_and_stores_status(fake, app_graph):
    claim = await queued()
    assert await service.run_claimed(app_graph, claim) == workflows.AWAITING
    found = await row()
    assert found.status == workflows.AWAITING and found.lease_owner is None and found.lease_expires_at is None
    assert found.error_code is None


async def test_resume_value_is_passed_to_the_graph(fake, fake_tools, app_graph, monkeypatch):
    claim = await queued()
    await service.run_claimed(app_graph, claim)
    seen = []
    original = service.run_graph

    async def spy(graph, payload, config):
        seen.append(payload)
        return await original(graph, payload, config)

    monkeypatch.setattr(service, "run_graph", spy)
    await workflows.transition("w1", (workflows.AWAITING,), status=workflows.QUEUED, resume_value="decided")
    second = await workflows.claim_next("worker-2", 30)
    assert second is not None and second.resume_value == "decided"
    await service.run_claimed(app_graph, second)
    assert seen[0].resume == "decided"


async def test_failed_run_stores_stopped_and_the_class_name_only(fake, app_graph):
    fake.failures = [RuntimeError("secret-token-123")]
    claim = await queued()
    assert await service.run_claimed(app_graph, claim) == workflows.STOPPED
    found = await row()
    assert found.status == workflows.STOPPED and found.error_code == "RuntimeError"
    events = await audit.events("run_failed", "w1")
    assert len(events) == 1 and events[0].detail == {"error_class": "RuntimeError"}
    async with engine.begin() as conn:
        dump = list((await conn.execute(text("SELECT row_to_json(a)::text FROM audit_events a"))).scalars())
        dump += list((await conn.execute(text("SELECT row_to_json(w)::text FROM workflows w"))).scalars())
    assert not any("secret-token-123" in d for d in dump)


async def test_lost_lease_cancels_the_run_and_writes_nothing(fake, app_graph, monkeypatch):
    monkeypatch.setattr(autoflow.config, "LEASE_TTL_SECONDS", 0.3)
    started, finished = [], []

    class Planner:
        async def ainvoke(self, prompt):
            started.append(1)
            if len(started) == 1:
                await asyncio.sleep(1.5)
                finished.append("first")
            return Plan(steps=fake.steps)

    fake.with_structured_output = lambda schema, **kw: Planner()
    claim = await queued(ttl=0.3)
    task = asyncio.create_task(service.run_claimed(app_graph, claim))
    await asyncio.sleep(0.15)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE workflows SET lease_expires_at = now() - interval '1 second' WHERE id = 'w1'"))
    taken = await workflows.claim_next("worker-2", 30)
    assert taken is not None and taken.fence == Fence("w1", "worker-2", 2)
    assert await asyncio.wait_for(task, 1.0) is None
    assert (await row()).lease_owner == "worker-2"
    assert await service.run_claimed(app_graph, taken) == workflows.AWAITING
    await asyncio.sleep(1.6)
    assert finished == [] and len(started) == 2
    found = await row()
    assert found.status == workflows.AWAITING and found.run_attempt == 2


async def test_heartbeat_keeps_a_long_run_alive(fake, app_graph, monkeypatch):
    monkeypatch.setattr(autoflow.config, "LEASE_TTL_SECONDS", 0.6)
    slow_planner(fake, 1.5, [])
    claim = await queued(ttl=0.6)
    task = asyncio.create_task(service.run_claimed(app_graph, claim))
    for _ in range(10):
        await asyncio.sleep(0.15)
        assert await workflows.claim_next("thief", 30) is None
    assert await task == workflows.AWAITING


async def test_lease_lost_inside_the_graph_writes_nothing(fake, app_graph, monkeypatch):
    class LosingPlanner:
        async def ainvoke(self, prompt):
            raise workflows.LeaseLost("gone")

    fake.with_structured_output = lambda schema, **kw: LosingPlanner()
    claim = await queued()
    assert await service.run_claimed(app_graph, claim) is None
    assert (await row()).status == workflows.RUNNING
    assert await audit.events("run_failed") == []


async def test_run_now_returns_none_when_the_claim_is_refused(fake, app_graph):
    await workflows.create("w1", "x")
    await workflows.cancel("w1")
    assert await service.run_now(app_graph, "w1", "o", allowed_from=(workflows.QUEUED,)) is None
    assert await service.run_now(app_graph, "missing", "o", allowed_from=(workflows.QUEUED,)) is None


async def test_run_now_claims_and_runs(fake, app_graph):
    await workflows.create("w1", "x")
    assert await service.run_now(app_graph, "w1", "o", allowed_from=(workflows.QUEUED,)) == workflows.AWAITING


async def awaiting(app_graph, workflow_id="w1") -> dict:
    claim = await queued(workflow_id)
    assert await service.run_claimed(app_graph, claim) == workflows.AWAITING
    return (await app_graph.aget_state(config_for(workflow_id))).interrupts[0].value


async def refused(call) -> service.ServiceError:
    with pytest.raises(service.ServiceError) as info:
        await call
    return info.value


def approve(app_graph, pending, actor="alice", workflow_id="w1"):
    return service.decide_approval(
        app_graph, workflow_id, pending["approval_id"], "approve", pending["payload_hash"], "", actor
    )


async def test_approve_enqueues_and_a_worker_finishes_the_step(fake, app_graph):
    pending = await awaiting(app_graph)
    await approve(app_graph, pending)
    found = await row()
    assert (found.status, found.resume_value) == (workflows.QUEUED, "decided")
    assert fake.step_prompts == []
    [event] = await audit.events("approval_decided", "w1")
    assert event.actor == "alice" and event.detail == {"approval_id": pending["approval_id"], "decision": "approve"}
    assert await worker.run_once(app_graph, "w-a") is True
    assert (await row()).status == workflows.COMPLETED and len(fake.step_prompts) == 2


async def test_decision_errors_carry_kind_and_code(fake, app_graph):
    pending = await awaiting(app_graph)
    missing = await refused(approve(app_graph, pending, workflow_id="missing"))
    assert (missing.kind, missing.code) == ("not_found", "workflow_not_found")
    stale = await refused(approve(app_graph, pending | {"approval_id": "old"}))
    assert (stale.kind, stale.code, stale.message) == ("conflict", "stale_approval_id", "That approval is out of date")
    wrong = await refused(approve(app_graph, pending | {"payload_hash": "0" * 64}))
    assert (wrong.kind, wrong.code) == ("conflict", "approval_stale")
    reasons = [e.detail["reason"] for e in await audit.events("approval_refused", "w1")]
    assert reasons == ["stale_approval_id", "stale"]
    assert (await row()).status == workflows.AWAITING


async def test_decision_recorded_but_workflow_cancelled_meanwhile_is_a_conflict(fake, app_graph, monkeypatch):
    pending = await awaiting(app_graph)
    real_decide = approvals.decide

    async def decide_then_cancel(*args, **kwargs):
        decided = await real_decide(*args, **kwargs)
        assert await workflows.cancel("w1")
        return decided

    monkeypatch.setattr(approvals, "decide", decide_then_cancel)
    error = await refused(approve(app_graph, pending))
    assert (error.kind, error.code) == ("conflict", "not_awaiting_approval")
    assert (await row()).status == workflows.CANCELLED


async def test_a_resume_racing_a_decision_runs_once(fake, app_graph):
    pending = await awaiting(app_graph)
    results = await asyncio.gather(approve(app_graph, pending), service.resume(app_graph, "w1"), return_exceptions=True)
    assert len([r for r in results if isinstance(r, service.ServiceError)]) == 1
    found = await row()
    assert (found.status, found.resume_value) == (workflows.QUEUED, "decided")
    assert await worker.run_once(app_graph, "w-a") is True
    assert await worker.run_once(app_graph, "w-a") is False
    assert (await row()).status == workflows.COMPLETED and len(fake.step_prompts) == 2


async def test_two_resumes_of_a_stopped_workflow_enqueue_once(fake, app_graph):
    fake.failures = [RuntimeError("down")]
    claim = await queued()
    assert await service.run_claimed(app_graph, claim) == workflows.STOPPED
    results = await asyncio.gather(service.resume(app_graph, "w1"), service.resume(app_graph, "w1"), return_exceptions=True)
    [error] = [r for r in results if isinstance(r, service.ServiceError)]
    assert (error.kind, error.code, error.message) == ("conflict", "not_stopped", "Workflow is queued, not stopped")
    found = await row()
    assert (found.status, found.resume_value) == (workflows.QUEUED, None)


async def test_resume_with_a_pending_approval_is_a_conflict(fake, app_graph):
    await awaiting(app_graph)
    error = await refused(service.resume(app_graph, "w1"))
    assert (error.kind, error.code, error.message) == ("conflict", "not_stopped", "Workflow is awaiting approval, not stopped")
    assert (await refused(service.resume(app_graph, "missing"))).kind == "not_found"


async def test_cancel_audits_and_a_second_cancel_is_a_conflict(fake, app_graph):
    await workflows.create("w1", "do it")
    await service.cancel("w1", "alice")
    assert (await row()).status == workflows.CANCELLED
    [event] = await audit.events("workflow_cancelled", "w1")
    assert event.actor == "alice"
    error = await refused(service.cancel("w1", "alice"))
    assert (error.kind, error.code, error.message) == ("conflict", "not_cancellable", "Workflow is cancelled and can't be cancelled")
    assert (await refused(service.cancel("missing", "alice"))).kind == "not_found"
    assert len(await audit.events("workflow_cancelled")) == 1


def test_service_error_carries_kind_code_and_message():
    e = service.ServiceError("conflict", "not_running", "nope")
    assert (e.kind, e.code, e.message) == ("conflict", "not_running", "nope")


async def test_finish_refuses_running(database):
    claim = await queued()
    with pytest.raises(ValueError):
        await workflows.finish(claim.fence, workflows.RUNNING)


async def checkpoint_count(workflow_id="w1") -> int:
    async with engine.begin() as conn:
        return (await conn.execute(text("SELECT count(*) FROM checkpoints WHERE thread_id = :t"), {"t": workflow_id})).scalar_one()


async def test_a_taken_over_run_cannot_write_a_checkpoint_over_the_new_owners(fake, app_graph):
    release = asyncio.Event()
    calls = []

    class Planner:
        async def ainvoke(self, prompt):
            calls.append(1)
            # Only A's call stalls, past its lease; B's returns at once.
            if len(calls) == 1:
                await release.wait()
            return Plan(steps=fake.steps)

    fake.with_structured_output = lambda schema, **kw: Planner()
    claim_a = await queued()
    run_a = asyncio.create_task(service.run_claimed(app_graph, claim_a))
    while not calls:
        await asyncio.sleep(0.01)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE workflows SET lease_expires_at = now() - interval '1 second' WHERE id = 'w1'"))
    claim_b = await workflows.claim_next("worker-2", 30)
    assert claim_b is not None
    assert await service.run_claimed(app_graph, claim_b) == workflows.AWAITING
    b_pending = (await app_graph.aget_state(config_for("w1"))).interrupts[0].value
    b_checkpoints = await checkpoint_count()

    release.set()
    assert await asyncio.wait_for(run_a, 5) is None
    assert await checkpoint_count() == b_checkpoints
    snapshot = await app_graph.aget_state(config_for("w1"))
    assert snapshot.interrupts and snapshot.interrupts[0].value["approval_id"] == b_pending["approval_id"]
    assert (await row()).status == workflows.AWAITING
    assert await audit.events("run_failed") == []


async def test_resume_restarts_an_awaiting_workflow_whose_checkpoint_has_no_pause(fake, app_graph):
    await awaiting(app_graph)
    # A checkpoint with no pause behind an `awaiting approval` row: what a zombie write used to leave.
    await app_graph.aupdate_state(config_for("w1"), {"plan": fake.steps}, as_node="plan")
    assert not (await app_graph.aget_state(config_for("w1"))).interrupts
    await service.resume(app_graph, "w1")
    found = await row()
    assert (found.status, found.resume_value) == (workflows.QUEUED, None)
    assert await worker.run_once(app_graph, "w-a") is True
    assert (await row()).status == workflows.AWAITING
    assert (await app_graph.aget_state(config_for("w1"))).interrupts
