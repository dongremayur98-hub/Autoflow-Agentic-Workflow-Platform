"""One end-to-end test per roadmap acceptance line for upgrade phase 4 (backend and database)."""

import asyncio
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from tests.helpers import alembic_config
from alembic.migration import MigrationContext
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine, func, select, text

import autoflow.config
from autoflow import approvals, ledger, service, worker, workflows
from autoflow.api import app
from autoflow.config import DATABASE_URL
from autoflow.db import engine, session
from autoflow.graph import config_for, workflow_status
from autoflow.models import Approval, Base, ToolExecution, Workflow, include_in_migrations
from autoflow.workflows import LeaseLost
from tests.conftest import Crash

ALEMBIC_INI = Path(__file__).resolve().parent.parent / "alembic.ini"


@pytest.fixture
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, actors, audit_events, tool_executions, approvals CASCADE"))
        await conn.execute(text("DELETE FROM checkpoint_writes"))
        await conn.execute(text("DELETE FROM checkpoint_blobs"))
        await conn.execute(text("DELETE FROM checkpoints"))


@pytest.fixture
async def client(clean, actor_keys, app_graph):
    app.state.graph = app_graph
    headers = {"Authorization": f"Bearer {actor_keys['admin']}"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=headers) as c:
        yield c


def save_call(text_arg: str = "memo") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "save", "args": {"text": text_arg}, "id": "c1", "type": "tool_call"}])


async def stored(workflow_id: str) -> Workflow:
    row = await workflows.get(workflow_id)
    assert row is not None
    return row


async def decide(app_graph, workflow_id: str, decision: str = "approve") -> None:
    pending, _ = await service.pending_interrupt(app_graph, workflow_id)
    await service.decide_approval(
        app_graph, workflow_id, pending["approval_id"], decision, pending["payload_hash"], "", "alice"
    )


async def ledger_rows() -> list[ToolExecution]:
    async with session() as s:
        return list(await s.scalars(select(ToolExecution).order_by(ToolExecution.id)))


async def settle(client, workflow_id: str) -> dict:
    for _ in range(10):
        body = (await client.get(f"/workflows/{workflow_id}", params={"wait": 10})).json()
        if body["status"] not in ("queued", "running"):
            return body
    raise AssertionError(f"workflow {workflow_id} never settled")


def test_alembic_upgrade_from_empty_and_downgrade_one_step_and_no_drift():
    config = alembic_config(ALEMBIC_INI)
    sync_engine = create_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))
    try:
        command.downgrade(config, "base")
        command.upgrade(config, "head")
        command.downgrade(config, "-1")
        command.upgrade(config, "head")
        with sync_engine.connect() as conn:
            context = MigrationContext.configure(conn, opts={"include_object": include_in_migrations})
            assert compare_metadata(context, Base.metadata) == []
    finally:
        command.upgrade(config, "head")
        sync_engine.dispose()


@pytest.mark.anyio
async def test_two_workers_race_for_one_workflow_one_runs(clean, fake, fake_tools, app_graph):
    await workflows.create("w1", "do it")
    results = await asyncio.gather(worker.run_once(app_graph, "worker-a"), worker.run_once(app_graph, "worker-b"))
    assert sorted(results) == [False, True]
    assert len(fake.plan_prompts) == 1
    row = await stored("w1")
    assert (row.status, row.run_attempt) == (workflows.AWAITING, 1)


@pytest.mark.anyio
async def test_killed_worker_is_taken_over_without_a_duplicate_tool_call(clean, fake, fake_tools, app_graph, monkeypatch):
    monkeypatch.setattr(autoflow.config, "LEASE_TTL_SECONDS", 1.0)
    fake.steps = ["save the memo"]
    fake.replies = [save_call(), AIMessage(content="memo saved")]
    await workflows.create("w1", "save a memo")
    assert await worker.run_once(app_graph, "worker-a") is True
    await decide(app_graph, "w1")
    assert await worker.run_once(app_graph, "worker-a") is True
    assert (await service.pending_interrupt(app_graph, "w1"))[0]["kind"] == "tool"
    await decide(app_graph, "w1")

    real_finish = ledger.finish

    async def die_before_recording(key, status, result=None, error=None, fence=None):
        # The process dies after the write ran and before its success is recorded.
        if status == ledger.SUCCEEDED:
            raise Crash()
        await real_finish(key, status, result=result, error=error, fence=fence)

    monkeypatch.setattr(ledger, "finish", die_before_recording)
    with pytest.raises(Crash):
        await worker.run_once(app_graph, "worker-a")
    monkeypatch.setattr(ledger, "finish", real_finish)
    assert [name for name, _ in fake_tools] == ["save"]
    [row] = await ledger_rows()
    assert row.status == ledger.STARTED
    dead = await stored("w1")
    assert (dead.status, dead.lease_owner) == (workflows.RUNNING, "worker-a")

    assert await worker.run_once(app_graph, "worker-b") is False
    await asyncio.sleep(1.3)
    assert await worker.run_once(app_graph, "worker-b") is True
    taken = await stored("w1")
    assert (taken.status, taken.run_attempt, taken.lease_owner) == (workflows.RECONCILE, 4, None)
    assert [name for name, _ in fake_tools] == ["save"]
    [row] = await ledger_rows()
    assert row.status == ledger.OUTCOME_UNKNOWN

    _, interrupt_id = await service.pending_interrupt(app_graph, "w1")
    assert interrupt_id is not None
    await service.answer_reconcile(app_graph, "w1", "done saved", interrupt_id, "alice")
    assert await worker.run_once(app_graph, "worker-b") is True
    assert (await stored("w1")).status == workflows.COMPLETED
    assert [name for name, _ in fake_tools] == ["save"]
    [row] = await ledger_rows()
    assert row.status == ledger.SUCCEEDED


@pytest.mark.anyio
async def test_zombie_worker_with_a_stale_fence_cannot_write_ledger_approval_or_status_rows(clean):
    await workflows.create("w1", "req")
    zombie = await workflows.claim_next("worker-a", 0.1)
    assert zombie is not None
    await asyncio.sleep(0.3)
    current = await workflows.claim_next("worker-b", 30)
    assert current is not None
    await ledger.begin("k1", "w1", 0, "save", {"text": "x"}, True, fence=current.fence)
    await approvals.request("w1", approvals.PLAN, 0, {"plan": ["a"]}, fence=current.fence)

    with pytest.raises(LeaseLost):
        await ledger.begin("k2", "w1", 0, "save", {"text": "y"}, True, fence=zombie.fence)
    with pytest.raises(LeaseLost):
        await ledger.finish("k1", ledger.SUCCEEDED, result="zombie", fence=zombie.fence)
    with pytest.raises(LeaseLost):
        await approvals.request("w1", approvals.PLAN, 1, {"plan": ["b"]}, fence=zombie.fence)
    assert await workflows.finish(zombie.fence, workflows.COMPLETED) is False
    assert await workflows.heartbeat(zombie.fence, 30) is False

    [row] = await ledger_rows()
    assert (row.idempotency_key, row.status, row.result) == ("k1", ledger.STARTED, None)
    async with session() as s:
        assert await s.scalar(select(func.count()).select_from(Approval)) == 1
    found = await stored("w1")
    assert (found.status, found.lease_owner, found.run_attempt) == (workflows.RUNNING, "worker-b", 2)


@pytest.mark.anyio
async def test_same_idempotency_key_twice_is_one_workflow_and_one_plan_call(client, fake, fake_tools, worker):
    headers = {"Idempotency-Key": "order-42"}
    first, second = await asyncio.gather(
        client.post("/workflows", json={"request": "do x"}, headers=headers),
        client.post("/workflows", json={"request": "do x"}, headers=headers),
    )
    assert sorted([first.status_code, second.status_code]) == [200, 202]
    assert first.json()["id"] == second.json()["id"]
    workflow_id = first.json()["id"]
    assert (await settle(client, workflow_id))["status"] == "awaiting approval"
    later = await client.post("/workflows", json={"request": "do x"}, headers=headers)
    assert (later.status_code, later.json()["id"]) == (200, workflow_id)
    assert len(fake.plan_prompts) == 1
    assert [w.id for w in await workflows.list_workflows()] == [workflow_id]


@pytest.mark.anyio
async def test_api_contract_202_poll_and_error_model(client, fake, fake_tools, worker):
    created = await client.post("/workflows", json={"request": "write a memo"})
    assert created.status_code == 202 and created.json()["status"] == "queued"
    workflow_id = created.json()["id"]
    body = await settle(client, workflow_id)
    assert body["status"] == "awaiting approval"
    pending = body["pending"]
    decision = {"decision": "approve", "payload_hash": pending["payload_hash"], "feedback": ""}
    approved = await client.post(f"/workflows/{workflow_id}/approvals/{pending['approval_id']}", json=decision)
    assert approved.status_code == 202 and approved.json()["status"] in ("queued", "running")
    body = await settle(client, workflow_id)
    assert body["status"] == "completed" and len(body["results"]) == len(body["plan"]) == 2

    refused = await client.post(f"/workflows/{workflow_id}/cancel")
    assert refused.status_code == 409
    error = refused.json()
    assert set(error) == {"code", "message", "request_id"}
    assert error["code"] == "not_cancellable" and error["request_id"] == refused.headers["X-Request-ID"]


@pytest.mark.anyio
async def test_stored_status_matches_the_graph_projection(clean, fake, fake_tools, finish_fails_once, app_graph):
    async def run(workflow_id: str) -> str | None:
        return await service.run_now(app_graph, workflow_id, "worker-a", allowed_from=(workflows.QUEUED,))

    async def agrees(workflow_id: str, expected: str) -> None:
        row = await stored(workflow_id)
        projected = workflow_status(await app_graph.aget_state(config_for(workflow_id)))
        assert row.status == expected
        if expected == workflows.CANCELLED:
            assert projected != workflows.CANCELLED
        else:
            assert projected == row.status

    await workflows.create("awaiting", "plan it")
    assert await run("awaiting") == workflows.AWAITING
    await agrees("awaiting", workflows.AWAITING)

    await workflows.create("completed", "do it")
    await run("completed")
    await decide(app_graph, "completed")
    assert await run("completed") == workflows.COMPLETED
    await agrees("completed", workflows.COMPLETED)

    await workflows.create("rejected", "do it")
    await run("rejected")
    await decide(app_graph, "rejected", "reject")
    assert await run("rejected") == workflows.REJECTED
    await agrees("rejected", workflows.REJECTED)

    fake.steps = []
    await workflows.create("failed", "nothing to do")
    assert await run("failed") == workflows.FAILED
    await agrees("failed", workflows.FAILED)

    fake.steps = ["save it"]
    fake.replies = [save_call()]
    await workflows.create("reconcile", "save a memo")
    await run("reconcile")
    await decide(app_graph, "reconcile")
    assert await run("reconcile") == workflows.AWAITING
    await agrees("reconcile", workflows.AWAITING)
    await decide(app_graph, "reconcile")
    assert await run("reconcile") == workflows.STOPPED
    await agrees("reconcile", workflows.STOPPED)
    await service.resume(app_graph, "reconcile")
    assert await run("reconcile") == workflows.RECONCILE
    await agrees("reconcile", workflows.RECONCILE)
    assert [name for name, _ in fake_tools] == ["save"]

    await workflows.create("cancelled-queued", "never runs")
    await service.cancel("cancelled-queued", "alice")
    await agrees("cancelled-queued", workflows.CANCELLED)
    await service.cancel("awaiting", "alice")
    await agrees("awaiting", workflows.CANCELLED)
