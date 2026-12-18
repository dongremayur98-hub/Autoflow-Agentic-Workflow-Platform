import asyncio

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import text

import autoflow.config
from autoflow import audit, service, workflows
from autoflow.db import engine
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


def test_service_error_carries_kind_code_and_message():
    e = service.ServiceError("conflict", "not_running", "nope")
    assert (e.kind, e.code, e.message) == ("conflict", "not_running", "nope")


async def test_finish_refuses_running(database):
    claim = await queued()
    with pytest.raises(ValueError):
        await workflows.finish(claim.fence, workflows.RUNNING)
