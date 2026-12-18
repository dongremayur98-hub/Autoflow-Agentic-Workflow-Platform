import hashlib
import json
from datetime import timedelta

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from autoflow import runlog, workflows
from autoflow.config import APPROVAL_TTL_SECONDS
from autoflow.db import session
from autoflow.models import Approval
from autoflow.nul import strip_nul
from autoflow.workflows import Fence

PLAN = "plan"
TOOL_BATCH = "tool_batch"

PENDING = "pending"
APPROVED = "approved"
REJECTED = "rejected"
REVISED = "revised"
EXPIRED = "expired"

DECISIONS = {"approve": APPROVED, "reject": REJECTED, "revise": REVISED}


class ApprovalNotFound(Exception):
    pass


class ApprovalConflict(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def hash_payload(payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def approval_id(workflow_id: str, kind: str, round: int) -> str:
    return hashlib.sha256(f"{workflow_id}:{kind}:{round}".encode()).hexdigest()[:32]


async def request(workflow_id: str, kind: str, round: int, payload: dict, fence: Fence | None = None) -> Approval:
    approval = approval_id(workflow_id, kind, round)
    # Hashed before stripping NULs, so an edit that only inserts a NUL is still a different payload.
    payload_hash = hash_payload(payload)
    insert_row = (
        insert(Approval)
        .values(
            id=approval,
            workflow_id=workflow_id,
            kind=kind,
            payload=strip_nul(payload),
            payload_hash=payload_hash,
            status=PENDING,
            expires_at=func.now() + timedelta(seconds=APPROVAL_TTL_SECONDS),
        )
        .on_conflict_do_nothing(index_elements=["id"])
        .returning(Approval.id)
    )
    async with session() as s:
        await workflows.check_fence(s, fence)
        created = (await s.execute(insert_row)).scalar() is not None
    if created:
        await runlog.record("approval", kind, workflow_id=workflow_id, approval_id=approval)
    async with session() as s:
        row = await s.get(Approval, approval)
    if row is None:
        raise RuntimeError("approval row missing after insert")
    # Same round, different payload: the earlier row must not be silently reused for something else.
    if row.payload_hash != payload_hash:
        raise ValueError("approval already requested with a different payload")
    return row


async def get(approval_id: str) -> Approval | None:
    async with session() as s:
        return await s.get(Approval, approval_id)


async def decide(
    approval_id: str, workflow_id: str, decision: str, payload_hash: str, actor: str, feedback: str = ""
) -> Approval:
    if decision not in DECISIONS:
        raise ValueError(f"unknown decision: {decision}")
    # One conditional UPDATE is the whole check-and-set, so two deciders can't both win.
    claim = (
        update(Approval)
        .where(
            Approval.id == approval_id,
            Approval.workflow_id == workflow_id,
            Approval.status == PENDING,
            Approval.payload_hash == payload_hash,
            Approval.expires_at > func.now(),
        )
        .values(status=DECISIONS[decision], decided_by=actor, decided_at=func.now(), feedback=feedback)
        .returning(Approval)
        .execution_options(synchronize_session=False)
    )
    # Raised after the block: leaving it by an exception would roll back the "expired" marking.
    async with session() as s:
        won = (await s.execute(claim)).scalars().first()
        if won is not None:
            return won
        row = (
            await s.execute(select(Approval, Approval.expires_at <= func.now()).where(Approval.id == approval_id))
        ).first()
        if row is None or row[0].workflow_id != workflow_id:
            reason = None
        else:
            current, past_expiry = row
            if current.status != PENDING:
                reason = "not_pending"
            elif past_expiry:
                await s.execute(
                    update(Approval)
                    .where(Approval.id == approval_id, Approval.status == PENDING)
                    .values(status=EXPIRED)
                )
                reason = "expired"
            else:
                reason = "stale"
    if reason is None:
        raise ApprovalNotFound(approval_id)
    raise ApprovalConflict(reason)


async def is_approved(workflow_id: str, payload_hash: str) -> bool:
    query = select(Approval.id).where(
        Approval.workflow_id == workflow_id,
        Approval.kind == TOOL_BATCH,
        Approval.status == APPROVED,
        Approval.payload_hash == payload_hash,
    )
    async with session() as s:
        return (await s.scalars(query)).first() is not None
