import asyncio

import pytest
from sqlalchemy import text

import autoflow.config
from autoflow import service, worker, workflows
from autoflow.db import engine

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, actors, audit_events, tool_executions, approvals CASCADE"))
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM checkpoint_writes"))
        await conn.execute(text("DELETE FROM checkpoint_blobs"))
        await conn.execute(text("DELETE FROM checkpoints"))


async def test_run_once_runs_a_queued_workflow_and_reports_true(fake, fake_tools, app_graph):
    await workflows.create("w1", "do it")
    assert await worker.run_once(app_graph, "w-a") is True
    found = await workflows.get("w1")
    assert found is not None and found.status == workflows.AWAITING


async def test_run_once_with_nothing_queued_is_false(fake, fake_tools, app_graph):
    assert await worker.run_once(app_graph, "w-a") is False


async def test_two_workers_race_one_runs(fake, fake_tools, app_graph):
    await workflows.create("w1", "do it")
    results = await asyncio.gather(worker.run_once(app_graph, "w-a"), worker.run_once(app_graph, "w-b"))
    assert sorted(results) == [False, True]
    assert len(fake.plan_prompts) == 1


async def test_a_dead_workers_workflow_is_taken_over(fake, fake_tools, app_graph):
    await workflows.create("w1", "do it")
    assert await workflows.claim_next("dead", 0.2) is not None
    await asyncio.sleep(0.4)
    assert await worker.run_once(app_graph, "w-b") is True
    found = await workflows.get("w1")
    assert found is not None
    assert found.status == workflows.AWAITING and found.run_attempt == 2


async def test_run_forever_stops_when_the_event_is_set(fake, fake_tools, app_graph, monkeypatch):
    monkeypatch.setattr(autoflow.config, "WORKER_POLL_SECONDS", 0.05)
    stop = asyncio.Event()
    task = asyncio.create_task(worker.run_forever(app_graph, "w", stop))
    await asyncio.sleep(0.2)
    assert not task.done()
    stop.set()
    await asyncio.wait_for(task, 2)


async def test_run_forever_survives_an_error_in_one_run(fake, fake_tools, app_graph, monkeypatch):
    monkeypatch.setattr(autoflow.config, "WORKER_POLL_SECONDS", 0.05)
    monkeypatch.setattr(autoflow.config, "WORKER_CONCURRENCY", 1)
    real = service.run_claimed
    calls = []

    async def flaky(graph, claim):
        calls.append(claim.fence.workflow_id)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return await real(graph, claim)

    monkeypatch.setattr(service, "run_claimed", flaky)
    await workflows.create("w1", "first")
    await workflows.create("w2", "second")
    stop = asyncio.Event()
    task = asyncio.create_task(worker.run_forever(app_graph, "w", stop))
    for _ in range(100):
        w2 = await workflows.get("w2")
        w1 = await workflows.get("w1")
        if len(calls) >= 2 and any(x is not None and x.status == workflows.AWAITING for x in (w1, w2)):
            break
        await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, 2)
    assert len(calls) >= 2
    statuses = [(await workflows.get(i)).status for i in ("w1", "w2")]  # type: ignore[union-attr]
    assert workflows.AWAITING in statuses
