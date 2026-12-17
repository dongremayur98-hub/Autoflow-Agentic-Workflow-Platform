import hashlib
import json
from datetime import timedelta

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from autoflow.config import APPROVAL_TTL_SECONDS
from autoflow.db import Approval, engine
from autoflow.ledger import strip_nul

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


async def request(workflow_id: str, kind: str, round: int, payload: dict) -> Approval:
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
    )
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await session.execute(insert_row)
        await session.commit()
        row = await session.get(Approval, approval)
    if row is None:
        raise RuntimeError("approval row missing after insert")
    # Same round, different payload: the earlier row must not be silently reused for something else.
    if row.payload_hash != payload_hash:
        raise ValueError("approval already requested with a different payload")
    return row


async def get(approval_id: str) -> Approval | None:
    async with AsyncSession(engine, expire_on_commit=False) as session:
        return await session.get(Approval, approval_id)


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
    async with AsyncSession(engine, expire_on_commit=False) as session:
        won = (await session.execute(claim)).scalars().first()
        if won is not None:
            await session.commit()
            return won
        row = (
            await session.execute(
                select(Approval, Approval.expires_at <= func.now()).where(Approval.id == approval_id)
            )
        ).first()
        if row is None or row[0].workflow_id != workflow_id:
            raise ApprovalNotFound(approval_id)
        current, past_expiry = row
        if current.status != PENDING:
            raise ApprovalConflict("not_pending")
        if past_expiry:
            await session.execute(
                update(Approval).where(Approval.id == approval_id, Approval.status == PENDING).values(status=EXPIRED)
            )
            await session.commit()
            raise ApprovalConflict("expired")
        raise ApprovalConflict("stale")


async def is_approved(workflow_id: str, payload_hash: str) -> bool:
    query = select(Approval.id).where(
        Approval.workflow_id == workflow_id,
        Approval.kind == TOOL_BATCH,
        Approval.status == APPROVED,
        Approval.payload_hash == payload_hash,
    )
    async with AsyncSession(engine) as session:
        return (await session.scalars(query)).first() is not None
