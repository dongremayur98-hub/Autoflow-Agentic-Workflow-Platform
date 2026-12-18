import asyncio

import pytest
from sqlalchemy import text

from autoflow import auth, workflows
from autoflow.db import engine

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, actors CASCADE"))


async def fetch(workflow_id):
    row = await workflows.get(workflow_id)
    assert row is not None
    return row


async def set_status(workflow_id, status):
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE workflows SET status = :s WHERE id = :i"), {"s": status, "i": workflow_id})


async def test_create_returns_queued_row():
    row, created = await workflows.create("w1", "do x")
    assert created and row.status == workflows.QUEUED and row.request == "do x"
    assert (await fetch("w1")).id == "w1"
    assert await workflows.get("nope") is None


async def test_same_key_same_owner_returns_the_existing_row():
    actor, _ = await auth.create_actor("a", "requester")
    first, c1 = await workflows.create("w1", "x", actor.id, "k")
    second, c2 = await workflows.create("w2", "y", actor.id, "k")
    assert c1 and not c2 and second.id == "w1" == first.id
    assert await workflows.get("w2") is None


async def test_same_key_different_owner_is_independent():
    a, _ = await auth.create_actor("a", "requester")
    b, _ = await auth.create_actor("b", "requester")
    _, c1 = await workflows.create("w1", "x", a.id, "k")
    _, c2 = await workflows.create("w2", "x", b.id, "k")
    assert c1 and c2


async def test_no_key_never_conflicts():
    a, _ = await auth.create_actor("a", "requester")
    assert (await workflows.create("w1", "x", a.id))[1]
    assert (await workflows.create("w2", "x", a.id))[1]
    assert (await workflows.create("w3", "x", None, "k"))[1]
    assert (await workflows.create("w4", "x", None, "k"))[1]


async def test_enqueue_only_from_allowed_status():
    await workflows.create("w1", "x")
    await set_status("w1", workflows.COMPLETED)
    assert not await workflows.enqueue("w1", (workflows.AWAITING,))
    assert (await fetch("w1")).status == workflows.COMPLETED


async def test_enqueue_stores_resume_value_without_nul():
    await workflows.create("w1", "x")
    await set_status("w1", workflows.AWAITING)
    before = (await fetch("w1")).updated_at
    assert await workflows.enqueue("w1", (workflows.AWAITING,), "re\x00try")
    row = await fetch("w1")
    assert row.status == workflows.QUEUED and row.resume_value == "retry"
    assert row.updated_at > before


async def test_enqueue_with_expected_attempt_refuses_a_row_that_ran_since():
    await workflows.create("w1", "x")
    await set_status("w1", workflows.RECONCILE)
    attempt = (await fetch("w1")).run_attempt
    assert not await workflows.enqueue("w1", (workflows.RECONCILE,), "skip", expected_attempt=attempt + 1)
    row = await fetch("w1")
    assert (row.status, row.resume_value) == (workflows.RECONCILE, None)
    assert await workflows.enqueue("w1", (workflows.RECONCILE,), "skip", expected_attempt=attempt)
    row = await fetch("w1")
    assert (row.status, row.resume_value) == (workflows.QUEUED, "skip")


async def test_concurrent_enqueue_has_one_winner():
    await workflows.create("w1", "x")
    await set_status("w1", workflows.AWAITING)
    results = await asyncio.gather(*[workflows.enqueue("w1", (workflows.AWAITING,)) for _ in range(10)])
    assert results.count(True) == 1


async def test_cancel_allowed_statuses_and_refused_when_running_or_terminal():
    for status in (workflows.QUEUED, workflows.AWAITING, workflows.RECONCILE, workflows.STOPPED):
        await workflows.create(f"ok-{status}", "x")
        await set_status(f"ok-{status}", status)
        assert await workflows.cancel(f"ok-{status}")
        assert (await fetch(f"ok-{status}")).status == workflows.CANCELLED
    for status in (workflows.RUNNING, *workflows.TERMINAL):
        await workflows.create(f"no-{status}", "x")
        await set_status(f"no-{status}", status)
        assert not await workflows.cancel(f"no-{status}")
        assert (await fetch(f"no-{status}")).status == status


async def test_list_filters_by_status_owner_and_offset():
    a, _ = await auth.create_actor("a", "requester")
    for i in range(3):
        await workflows.create(f"w{i}", "x", a.id if i < 2 else None)
    await set_status("w0", workflows.COMPLETED)
    assert [w.id for w in await workflows.list_workflows()] == ["w2", "w1", "w0"]
    assert [w.id for w in await workflows.list_workflows(owner_actor_id=a.id)] == ["w1", "w0"]
    assert [w.id for w in await workflows.list_workflows(status=workflows.COMPLETED)] == ["w0"]
    assert [w.id for w in await workflows.list_workflows(limit=1, offset=1)] == ["w1"]


async def test_duplicate_id_with_null_key_raises():
    await workflows.create("w1", "x")
    with pytest.raises(ValueError):
        await workflows.create("w1", "x")


async def test_duplicate_id_with_different_key_raises():
    a, _ = await auth.create_actor("a", "requester")
    await workflows.create("w1", "x", a.id, "k1")
    with pytest.raises(ValueError):
        await workflows.create("w1", "x", a.id, "k2")


async def test_keyless_rows_are_never_returned_for_a_keyed_create():
    a, _ = await auth.create_actor("a", "requester")
    await workflows.create("w1", "x", a.id)
    await workflows.create("w2", "x", a.id)
    with pytest.raises(ValueError):
        await workflows.create("w1", "x", a.id, "k")
