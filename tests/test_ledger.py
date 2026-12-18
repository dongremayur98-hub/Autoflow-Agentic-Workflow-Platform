import asyncio
import inspect

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from autoflow import ledger
from autoflow.db import engine
from autoflow.models import ToolExecution

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE tool_executions"))


async def make(key="k1", workflow_id="w1"):
    return await ledger.begin(key, workflow_id, 0, "save", {"text": "hi"}, True)


async def reread(key):
    async with AsyncSession(engine) as session:
        return await session.scalar(select(ToolExecution).where(ToolExecution.idempotency_key == key))


def test_key_is_stable_and_ignores_the_provider_call_id():
    assert ledger.idempotency_key("w", "m", 0) == ledger.idempotency_key("w", "m", 0)
    assert ledger.idempotency_key("w", "m", 0) != ledger.idempotency_key("w", "m", 1)
    assert ledger.idempotency_key("w", "m", 0) != ledger.idempotency_key("w2", "m", 0)
    assert list(inspect.signature(ledger.idempotency_key).parameters) == ["workflow_id", "message_id", "index"]


async def test_begin_creates_once():
    row, created = await make()
    again, created_again = await make()
    assert (created, created_again) == (True, False)
    assert row.id == again.id
    assert row.status == ledger.STARTED
    assert row.attempt == 1
    assert len(row.args_hash) == 64
    async with AsyncSession(engine) as session:
        assert await session.scalar(select(func.count()).select_from(ToolExecution)) == 1


async def test_concurrent_begin_creates_exactly_one():
    results = await asyncio.gather(*(make() for _ in range(10)))
    assert [created for _, created in results].count(True) == 1


async def test_args_hash_ignores_key_order():
    a, _ = await ledger.begin("a", "w1", 0, "t", {"x": 1, "y": 2}, False)
    b, _ = await ledger.begin("b", "w1", 0, "t", {"y": 2, "x": 1}, False)
    assert a.args_hash == b.args_hash


async def test_finish_stores_a_list_result_as_json():
    await make()
    result = [{"type": "text", "text": "hi"}]
    await ledger.finish("k1", ledger.SUCCEEDED, result=result)
    row = await reread("k1")
    assert row is not None
    assert row.result == result
    assert row.status == ledger.SUCCEEDED
    assert row.finished_at is not None


async def test_finish_stores_an_error():
    await make()
    await ledger.finish("k1", ledger.FAILED_PERMANENT, error="bad")
    row = await reread("k1")
    assert row is not None
    assert (row.status, row.error) == (ledger.FAILED_PERMANENT, "bad")


async def test_resolve_maps_decisions():
    for key in ("a", "b", "c"):
        await make(key)
        await ledger.finish(key, ledger.OUTCOME_UNKNOWN)
    await ledger.resolve("a", "retry")
    await ledger.resolve("b", "done", "ok")
    await ledger.resolve("c", "skip")
    a, b, c = await reread("a"), await reread("b"), await reread("c")
    assert a is not None and b is not None and c is not None
    assert a.status == ledger.RETRY
    assert (b.status, b.result) == (ledger.SUCCEEDED, "ok")
    assert c.status == ledger.SKIPPED
    with pytest.raises(ValueError):
        await ledger.resolve("a", "maybe")


async def test_resolve_changes_only_an_unknown_outcome():
    await make()
    await ledger.finish("k1", ledger.SUCCEEDED, result="saved")
    with pytest.raises(ValueError, match="not awaiting reconciliation"):
        await ledger.resolve("k1", "retry")
    row = await reread("k1")
    assert row is not None
    assert (row.status, row.result) == (ledger.SUCCEEDED, "saved")


async def test_restart_increments_attempt():
    await make()
    await ledger.finish("k1", ledger.FAILED_TRANSIENT, error="timeout")
    restarted = await ledger.restart("k1", ledger.FAILED_TRANSIENT)
    assert restarted is not None
    row = await reread("k1")
    assert row is not None
    assert (row.status, row.attempt, row.finished_at) == (ledger.STARTED, 2, None)


async def test_unknown_for_lists_oldest_first_for_one_workflow():
    await make("a")
    await make("b")
    await make("c", workflow_id="other")
    await make("d")
    for key in ("b", "a", "c"):
        await ledger.finish(key, ledger.OUTCOME_UNKNOWN)
    assert [r.idempotency_key for r in await ledger.unknown_for("w1")] == ["a", "b"]


@pytest.mark.parametrize(
    "status, created, safe, expected",
    [
        (ledger.STARTED, True, False, "run"),
        (ledger.SUCCEEDED, True, False, "run"),
        (ledger.SUCCEEDED, False, False, "reuse"),
        (ledger.SUCCEEDED, False, True, "reuse"),
        (ledger.FAILED_PERMANENT, False, False, "reuse"),
        (ledger.SKIPPED, False, False, "reuse"),
        (ledger.RETRY, False, False, "run"),
        (ledger.STARTED, False, True, "run"),
        (ledger.STARTED, False, False, "reconcile"),
        (ledger.OUTCOME_UNKNOWN, False, True, "run"),
        (ledger.OUTCOME_UNKNOWN, False, False, "reconcile"),
        (ledger.FAILED_TRANSIENT, False, True, "run"),
        (ledger.FAILED_TRANSIENT, False, False, "reconcile"),
    ],
)
def test_next_action_table(status, created, safe, expected):
    row = ToolExecution(status=status)
    assert ledger.next_action(row, created, safe) == expected


async def test_begin_strips_nul_from_args_recursively():
    args = {"te\x00xt": "a\x00b", "nested": [{"k": "\x00x"}, "y\x00"]}
    row, _ = await ledger.begin("k1", "w1", 0, "save", args, True)
    assert row.args == {"text": "ab", "nested": [{"k": "x"}, "y"]}
    again, created = await ledger.begin("k1", "w1", 0, "save", args, True)
    assert created is False
    assert again.args_hash == row.args_hash


async def test_finish_strips_nul_from_result_and_error():
    await make()
    await ledger.finish("k1", ledger.SUCCEEDED, result=[{"type": "text", "text": "a\x00b"}], error="bad\x00")
    row = await reread("k1")
    assert row is not None
    assert row.result == [{"type": "text", "text": "ab"}]
    assert row.error == "bad"
    await ledger.finish("k1", ledger.SUCCEEDED, result="a\x00b")
    row = await reread("k1")
    assert row is not None
    assert row.result == "ab"


async def test_resolve_done_strips_nul_from_the_result():
    await make()
    await ledger.finish("k1", ledger.OUTCOME_UNKNOWN)
    await ledger.resolve("k1", "done", "it\x00 worked")
    row = await reread("k1")
    assert row is not None
    assert row.result == "it worked"


async def test_begin_refuses_a_key_that_belongs_to_another_call():
    await make()
    with pytest.raises(ValueError, match="different call"):
        await ledger.begin("k1", "w1", 0, "delete", {"text": "hi"}, True)
    with pytest.raises(ValueError, match="different call"):
        await ledger.begin("k1", "w1", 0, "save", {"text": "other"}, True)
    row = await reread("k1")
    assert row is not None
    assert (row.tool_name, row.args) == ("save", {"text": "hi"})
