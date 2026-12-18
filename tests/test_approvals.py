import asyncio

import pytest
from sqlalchemy import text

from uuid import uuid4

from autoflow import approvals, runlog
from autoflow.db import engine
from tests.conftest import empty_ledger

pytestmark = pytest.mark.anyio

PAYLOAD = {"tool_calls": [{"name": "save", "args": {"text": "x"}}]}


@pytest.fixture(autouse=True)
async def clean(database):
    await empty_ledger()


async def test_hash_ignores_key_order():
    assert approvals.hash_payload({"a": 1, "b": 2}) == approvals.hash_payload({"b": 2, "a": 1})


async def test_request_is_idempotent():
    a = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    b = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    assert a.id == b.id
    async with engine.connect() as conn:
        assert (await conn.execute(text("SELECT count(*) FROM approvals"))).scalar() == 1


async def test_request_with_different_payload_for_same_round_raises():
    await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    with pytest.raises(ValueError):
        await approvals.request("w1", approvals.PLAN, 0, {"other": 1})


async def test_decide_approve_sets_actor_and_time():
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    done = await approvals.decide(row.id, "w1", "approve", row.payload_hash, "alice", "ok")
    assert done.status == approvals.APPROVED
    assert done.decided_by == "alice"
    assert done.decided_at is not None
    assert done.feedback == "ok"


async def test_wrong_hash_is_stale_and_changes_nothing():
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    with pytest.raises(approvals.ApprovalConflict) as e:
        await approvals.decide(row.id, "w1", "approve", "bad", "alice")
    assert e.value.reason == "stale"
    after = await approvals.get(row.id)
    assert after and after.status == approvals.PENDING


async def test_replay_is_not_pending():
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    await approvals.decide(row.id, "w1", "approve", row.payload_hash, "alice")
    with pytest.raises(approvals.ApprovalConflict) as e:
        await approvals.decide(row.id, "w1", "reject", row.payload_hash, "bob")
    assert e.value.reason == "not_pending"


async def test_expired_approval_is_marked_and_refused(monkeypatch):
    monkeypatch.setattr("autoflow.approvals.APPROVAL_TTL_SECONDS", -1)
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    with pytest.raises(approvals.ApprovalConflict) as e:
        await approvals.decide(row.id, "w1", "approve", row.payload_hash, "alice")
    assert e.value.reason == "expired"
    after = await approvals.get(row.id)
    assert after and after.status == approvals.EXPIRED


async def test_decide_other_workflows_approval_is_not_found():
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    with pytest.raises(approvals.ApprovalNotFound):
        await approvals.decide(row.id, "w2", "approve", row.payload_hash, "alice")
    with pytest.raises(approvals.ApprovalNotFound):
        await approvals.decide("nope", "w1", "approve", row.payload_hash, "alice")


async def test_bad_decision_is_value_error():
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    with pytest.raises(ValueError):
        await approvals.decide(row.id, "w1", "maybe", row.payload_hash, "alice")


async def test_two_concurrent_decisions_one_wins():
    row = await approvals.request("w1", approvals.PLAN, 0, PAYLOAD)
    results = await asyncio.gather(
        approvals.decide(row.id, "w1", "approve", row.payload_hash, "alice"),
        approvals.decide(row.id, "w1", "reject", row.payload_hash, "bob"),
        return_exceptions=True,
    )
    assert sum(isinstance(r, approvals.Approval) for r in results) == 1
    assert sum(isinstance(r, approvals.ApprovalConflict) for r in results) == 1


async def test_is_approved_matches_hash_only():
    batch = await approvals.request("w1", approvals.TOOL_BATCH, 0, PAYLOAD)
    plan = await approvals.request("w3", approvals.PLAN, 0, PAYLOAD)
    assert not await approvals.is_approved("w1", batch.payload_hash)
    await approvals.decide(batch.id, "w1", "approve", batch.payload_hash, "alice")
    await approvals.decide(plan.id, "w3", "approve", plan.payload_hash, "alice")
    assert not await approvals.is_approved("w3", plan.payload_hash)
    assert await approvals.is_approved("w1", batch.payload_hash)
    assert not await approvals.is_approved("w1", "wrong")
    assert not await approvals.is_approved("w2", batch.payload_hash)


def nul_batch(text: str):
    from langchain_core.messages import AIMessage

    from autoflow.nodes import WRITE_REASON, batch_payload

    call = {"name": "save", "args": {"text": text}, "id": "1", "type": "tool_call"}
    message = AIMessage("", id="m1", tool_calls=[call])
    return batch_payload(message, [(message.tool_calls[0], WRITE_REASON)])


async def test_batches_that_differ_only_by_a_nul_hash_differently():
    assert approvals.hash_payload(nul_batch("a\x00b")) != approvals.hash_payload(nul_batch("ab"))


async def test_request_stores_the_payload_without_nul_but_hashes_it_with_nul():
    payload = nul_batch("a\x00b")
    row = await approvals.request("w1", approvals.TOOL_BATCH, 0, payload)
    assert row.payload_hash == approvals.hash_payload(payload)
    assert row.payload["calls"][0]["args"] == {"text": "ab"}
    # A NUL-only edit is a different payload for the same round.
    with pytest.raises(ValueError):
        await approvals.request("w1", approvals.TOOL_BATCH, 0, nul_batch("ab"))


async def test_requesting_an_approval_records_one_event_even_when_requested_twice():
    workflow_id = f"w-{uuid4().hex[:8]}"
    row = await approvals.request(workflow_id, approvals.PLAN, 0, PAYLOAD)
    await approvals.request(workflow_id, approvals.PLAN, 0, PAYLOAD)
    events = [e for e in await runlog.events(workflow_id) if e.kind == "approval"]
    assert [(e.name, e.detail) for e in events] == [(approvals.PLAN, {"approval_id": row.id})]
