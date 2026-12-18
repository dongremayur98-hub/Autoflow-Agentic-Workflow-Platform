import asyncio

import pytest
from sqlalchemy import text

from autoflow import workflows
from autoflow.db import engine, session
from autoflow.workflows import Fence, LeaseLost

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows, actors CASCADE"))


async def fetch(workflow_id):
    row = await workflows.get(workflow_id)
    assert row is not None
    return row


async def test_claim_next_takes_the_oldest_queued_and_sets_lease():
    await workflows.create("w1", "a")
    await workflows.create("w2", "b")
    claim = await workflows.claim_next("owner-1", 30)
    assert claim is not None
    assert claim.workflow.id == "w1" and claim.fence == Fence("w1", "owner-1", 1)
    row = await fetch("w1")
    assert row.status == workflows.RUNNING and row.lease_owner == "owner-1"
    assert row.lease_expires_at is not None and row.run_attempt == 1
    assert (await fetch("w2")).status == workflows.QUEUED


async def test_claim_next_returns_none_when_nothing_is_runnable():
    assert await workflows.claim_next("o", 30) is None
    await workflows.create("w1", "a")
    await workflows.cancel("w1")
    assert await workflows.claim_next("o", 30) is None


async def test_two_claimers_one_workflow_one_winner():
    await workflows.create("w1", "a")
    results = await asyncio.gather(workflows.claim_next("a", 30), workflows.claim_next("b", 30))
    assert len([r for r in results if r is not None]) == 1


async def test_ten_claimers_five_workflows_each_taken_once():
    for i in range(5):
        await workflows.create(f"w{i}", "x")
    results = await asyncio.gather(*(workflows.claim_next(f"o{i}", 30) for i in range(10)))
    taken = [r.workflow.id for r in results if r is not None]
    assert sorted(taken) == [f"w{i}" for i in range(5)]


async def test_expired_lease_is_reclaimed_with_a_higher_attempt():
    await workflows.create("w1", "a")
    first = await workflows.claim_next("a", 0.1)
    assert first is not None
    await asyncio.sleep(0.3)
    second = await workflows.claim_next("b", 30)
    assert second is not None and second.fence == Fence("w1", "b", 2)


async def test_live_lease_is_not_reclaimed():
    await workflows.create("w1", "a")
    await workflows.claim_next("a", 30)
    assert await workflows.claim_next("b", 30) is None
    assert await workflows.claim("w1", "b", 30, (workflows.QUEUED,)) is None


async def test_heartbeat_extends_the_lease_for_the_owner_only():
    await workflows.create("w1", "a")
    claim = await workflows.claim_next("a", 0.2)
    assert claim is not None
    assert await workflows.heartbeat(claim.fence, 30)
    await asyncio.sleep(0.4)
    assert await workflows.claim_next("b", 30) is None
    assert not await workflows.heartbeat(Fence("w1", "b", 1), 30)
    assert not await workflows.heartbeat(Fence("w1", "a", 99), 30)


async def test_finish_with_a_stale_fence_changes_nothing():
    await workflows.create("w1", "a")
    old = await workflows.claim_next("a", 0.1)
    assert old is not None
    await asyncio.sleep(0.3)
    new = await workflows.claim_next("b", 30)
    assert new is not None
    assert not await workflows.finish(old.fence, workflows.COMPLETED)
    row = await fetch("w1")
    assert row.status == workflows.RUNNING and row.lease_owner == "b"


async def test_finish_clears_lease_and_stores_status_and_error_code():
    await workflows.create("w1", "a")
    claim = await workflows.claim_next("a", 30)
    assert claim is not None
    assert await workflows.finish(claim.fence, workflows.FAILED, "boom")
    row = await fetch("w1")
    assert row.status == workflows.FAILED and row.error_code == "boom"
    assert row.lease_owner is None and row.lease_expires_at is None and row.resume_value is None


async def test_claim_returns_the_stored_resume_value_once():
    await workflows.create("w1", "a")
    await workflows.claim_next("a", 30)
    row = await fetch("w1")
    await workflows.transition("w1", (workflows.RUNNING,), status=workflows.AWAITING, lease_owner=None, lease_expires_at=None)
    assert row.run_attempt == 1
    assert await workflows.enqueue("w1", (workflows.AWAITING,), "decided")
    claim = await workflows.claim_next("a", 30)
    assert claim is not None and claim.resume_value == "decided"
    assert (await fetch("w1")).resume_value is None
    assert await workflows.finish(claim.fence, workflows.STOPPED)
    assert await workflows.enqueue("w1", (workflows.STOPPED,))
    again = await workflows.claim_next("a", 30)
    assert again is not None and again.resume_value is None


async def test_claim_specific_from_awaiting_with_explicit_resume_value():
    await workflows.create("w1", "a")
    await workflows.transition("w1", (workflows.QUEUED,), status=workflows.AWAITING, resume_value="stored")
    assert await workflows.claim("w1", "a", 30, (workflows.QUEUED,)) is None
    claim = await workflows.claim("w1", "a", 30, (workflows.AWAITING,), "explicit")
    assert claim is not None and claim.resume_value == "explicit"
    assert claim.fence == Fence("w1", "a", 1)
    assert (await fetch("w1")).resume_value is None


async def test_claim_specific_falls_back_to_stored_resume_value():
    await workflows.create("w1", "a")
    await workflows.transition("w1", (workflows.QUEUED,), status=workflows.AWAITING, resume_value="stored")
    claim = await workflows.claim("w1", "a", 30, (workflows.AWAITING,))
    assert claim is not None and claim.resume_value == "stored"


async def test_cancel_and_claim_race_has_one_winner():
    for i in range(10):
        wid = f"w{i}"
        await workflows.create(wid, "a")
        cancelled, claim = await asyncio.gather(workflows.cancel(wid), workflows.claim_next("o", 30))
        status = (await fetch(wid)).status
        if cancelled:
            assert status == workflows.CANCELLED
        else:
            assert status == workflows.RUNNING
        assert (claim is not None) == (not cancelled)


async def test_check_fence_raises_for_a_stale_attempt_and_passes_for_none():
    await workflows.create("w1", "a")
    claim = await workflows.claim_next("a", 0.1)
    assert claim is not None
    async with session() as s:
        await workflows.check_fence(s, None)
        await workflows.check_fence(s, claim.fence)
    await asyncio.sleep(0.3)
    await workflows.claim_next("b", 30)
    async with session() as s:
        with pytest.raises(LeaseLost):
            await workflows.check_fence(s, claim.fence)
