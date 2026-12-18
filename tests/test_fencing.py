import asyncio
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import func, select, text

from autoflow import approvals, ledger, workflows
from autoflow.db import engine, session
from autoflow.graph import config_for
from autoflow.models import Approval, ToolExecution
from autoflow.nodes import tools_node
from autoflow.state import WorkflowState
from autoflow.workflows import Fence, FencedSaver, LeaseLost

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE tool_executions, approvals, workflows, actors CASCADE"))


async def fences() -> tuple[Fence, Fence]:
    await workflows.create("w1", "req")
    old = await workflows.claim_next("A", 0.1)
    assert old is not None
    await asyncio.sleep(0.3)
    new = await workflows.claim_next("B", 30)
    assert new is not None
    return old.fence, new.fence


async def count(model) -> int:
    async with session() as s:
        return await s.scalar(select(func.count()).select_from(model)) or 0


async def row(key) -> ToolExecution:
    async with session() as s:
        found = await s.scalar(select(ToolExecution).where(ToolExecution.idempotency_key == key))
    assert found is not None
    return found


async def test_begin_with_a_stale_fence_raises_and_writes_nothing():
    old, _ = await fences()
    with pytest.raises(LeaseLost):
        await ledger.begin("k1", "w1", 0, "save", {}, True, fence=old)
    assert await count(ToolExecution) == 0


async def test_finish_with_a_stale_fence_raises_and_writes_nothing():
    await workflows.create("w1", "req")
    await ledger.begin("k1", "w1", 0, "save", {}, True)
    old, _ = await fences_for_existing()
    with pytest.raises(LeaseLost):
        await ledger.finish("k1", ledger.SUCCEEDED, result="x", fence=old)
    assert (await row("k1")).status == ledger.STARTED


async def fences_for_existing() -> tuple[Fence, Fence]:
    old = await workflows.claim_next("A", 0.1)
    assert old is not None
    await asyncio.sleep(0.3)
    new = await workflows.claim_next("B", 30)
    assert new is not None
    return old.fence, new.fence


async def test_resolve_with_a_stale_fence_raises_and_writes_nothing():
    await workflows.create("w1", "req")
    await ledger.begin("k1", "w1", 0, "save", {}, True)
    await ledger.finish("k1", ledger.OUTCOME_UNKNOWN)
    old, _ = await fences_for_existing()
    with pytest.raises(LeaseLost):
        await ledger.resolve("k1", "skip", fence=old)
    assert (await row("k1")).status == ledger.OUTCOME_UNKNOWN


async def test_request_with_a_stale_fence_raises_and_writes_nothing():
    old, _ = await fences()
    with pytest.raises(LeaseLost):
        await approvals.request("w1", approvals.PLAN, 0, {"plan": ["a"]}, fence=old)
    assert await count(Approval) == 0


async def test_current_fence_writes_normally():
    _, new = await fences()
    r, created = await ledger.begin("k1", "w1", 0, "save", {}, True, fence=new)
    assert created
    await ledger.finish("k1", ledger.OUTCOME_UNKNOWN, fence=new)
    await ledger.resolve("k1", "skip", fence=new)
    assert (await row("k1")).status == ledger.SKIPPED
    await approvals.request("w1", approvals.PLAN, 0, {"plan": ["a"]}, fence=new)
    assert await count(Approval) == 1


async def test_no_fence_behaves_as_before():
    r, created = await ledger.begin("k1", "w1", 0, "save", {}, True)
    assert created
    await ledger.finish("k1", ledger.SUCCEEDED, result="x")
    await approvals.request("w1", approvals.PLAN, 0, {"plan": ["a"]})
    assert (await row("k1")).status == ledger.SUCCEEDED


async def test_restart_changes_only_the_expected_status():
    await ledger.begin("k1", "w1", 0, "save", {}, True)
    await ledger.finish("k1", ledger.SUCCEEDED, result="x")
    assert await ledger.restart("k1", ledger.STARTED) is None
    unchanged = await row("k1")
    assert (unchanged.status, unchanged.attempt) == (ledger.SUCCEEDED, 1)
    restarted = await ledger.restart("k1", ledger.SUCCEEDED)
    assert restarted is not None and (restarted.status, restarted.attempt) == (ledger.STARTED, 2)


async def test_restart_with_a_stale_fence_raises():
    await ledger.begin("k1", "w1", 0, "save", {}, True)
    await ledger.finish("k1", ledger.FAILED_TRANSIENT)
    old, _ = await fences_for_existing_after_create()
    with pytest.raises(LeaseLost):
        await ledger.restart("k1", ledger.FAILED_TRANSIENT, fence=old)
    assert (await row("k1")).status == ledger.FAILED_TRANSIENT


async def fences_for_existing_after_create():
    await workflows.create("w1", "req")
    return await fences_for_existing()


async def test_tools_node_with_a_stale_fence_stops_before_running_the_tool(ledger_tools):
    old, _ = await fences()
    message = AIMessage("", id="m1", tool_calls=[{"name": "lookup", "args": {"q": "a"}, "id": "c1"}])
    state = WorkflowState(request="x", messages=[message])
    with pytest.raises(LeaseLost):
        await tools_node(state, config_for("w1", old))
    assert ledger_tools.invocations.get("lookup", 0) == 0
    assert await count(ToolExecution) == 0


def saver_config(thread_id: str, fence: Fence | None, checkpoint_id: str | None = None) -> RunnableConfig:
    configurable: dict = {"thread_id": thread_id, "checkpoint_ns": "", "fence": fence}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return RunnableConfig(configurable=configurable)


async def saved_rows(table: str, thread_id: str) -> int:
    async with engine.begin() as conn:
        return (await conn.execute(text(f"SELECT count(*) FROM {table} WHERE thread_id = :t"), {"t": thread_id})).scalar_one()


async def test_saver_writes_with_no_fence(database):
    assert isinstance(database, FencedSaver)
    thread = uuid4().hex
    saved = await database.aput(saver_config(thread, None), empty_checkpoint(), {"step": -1}, {})
    await database.aput_writes(saver_config(thread, None, saved.get("configurable", {})["checkpoint_id"]), [("x", 1)], "task-1")
    assert (await saved_rows("checkpoints", thread), await saved_rows("checkpoint_writes", thread)) == (1, 1)
    async with engine.begin() as conn:
        metadata = (await conn.execute(text("SELECT metadata FROM checkpoints WHERE thread_id = :t"), {"t": thread})).scalar_one()
    assert "fence" not in metadata


async def test_saver_with_a_stale_fence_raises_and_writes_nothing(database):
    old, new = await fences()
    thread = uuid4().hex
    saved = await database.aput(saver_config(thread, new), empty_checkpoint(), {"step": -1}, {})
    checkpoint_id = saved.get("configurable", {})["checkpoint_id"]
    with pytest.raises(LeaseLost):
        await database.aput(saver_config(thread, old, checkpoint_id), empty_checkpoint(), {"step": 0}, {})
    with pytest.raises(LeaseLost):
        await database.aput_writes(saver_config(thread, old, checkpoint_id), [("x", 1)], "task-1")
    assert (await saved_rows("checkpoints", thread), await saved_rows("checkpoint_writes", thread)) == (1, 0)
