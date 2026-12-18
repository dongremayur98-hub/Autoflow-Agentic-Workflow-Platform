from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.postgresql import insert

from autoflow.db import session
from autoflow.models import Workflow
from autoflow.nul import strip_nul

QUEUED = "queued"
RUNNING = "running"
AWAITING = "awaiting approval"
RECONCILE = "needs reconciliation"
STOPPED = "stopped"
FAILED = "failed"
REJECTED = "rejected"
COMPLETED = "completed"
CANCELLED = "cancelled"
TERMINAL = (FAILED, REJECTED, COMPLETED, CANCELLED)


async def create(
    workflow_id: str, request: str, owner_actor_id: int | None = None, idempotency_key: str | None = None
) -> tuple[Workflow, bool]:
    async with session() as s:
        stmt = (
            insert(Workflow)
            .values(id=workflow_id, request=request, owner_actor_id=owner_actor_id, idempotency_key=idempotency_key, status=QUEUED)
            .on_conflict_do_nothing()
            .returning(Workflow)
        )
        row = (await s.execute(stmt)).scalar_one_or_none()
        if row is not None:
            return row, True
        if idempotency_key is None:
            raise ValueError(f"Workflow id {workflow_id} already exists")
        existing = await s.scalar(
            select(Workflow).where(Workflow.owner_actor_id == owner_actor_id, Workflow.idempotency_key == idempotency_key)
        )
        # Nothing under this key means the clash was on the id alone.
        if existing is None:
            raise ValueError(f"Workflow id {workflow_id} already exists")
        return existing, False


async def get(workflow_id: str) -> Workflow | None:
    async with session() as s:
        return await s.get(Workflow, workflow_id)


async def list_workflows(
    limit: int = 20, offset: int = 0, owner_actor_id: int | None = None, status: str | None = None
) -> list[Workflow]:
    query = select(Workflow).order_by(Workflow.created_at.desc(), Workflow.id.desc()).limit(limit).offset(offset)
    if owner_actor_id is not None:
        query = query.where(Workflow.owner_actor_id == owner_actor_id)
    if status is not None:
        query = query.where(Workflow.status == status)
    async with session() as s:
        return list(await s.scalars(query))


async def transition(
    workflow_id: str, allowed_from: tuple[str, ...], expected_attempt: int | None = None, **values
) -> bool:
    # Compare-and-set: the WHERE clause is the check, so only one concurrent caller sees a row come back.
    conditions = [Workflow.id == workflow_id, Workflow.status.in_(allowed_from)]
    if expected_attempt is not None:
        # Every claim bumps run_attempt, so this also refuses a row that ran and came back to the same status.
        conditions.append(Workflow.run_attempt == expected_attempt)
    stmt = update(Workflow).where(*conditions).values(updated_at=func.now(), **values).returning(Workflow.id)
    async with session() as s:
        return (await s.execute(stmt)).first() is not None


async def enqueue(
    workflow_id: str, allowed_from: tuple[str, ...], resume_value: str | None = None, expected_attempt: int | None = None
) -> bool:
    value = strip_nul(resume_value) if resume_value is not None else None
    return await transition(workflow_id, allowed_from, expected_attempt, status=QUEUED, resume_value=value)


async def cancel(workflow_id: str) -> bool:
    return await transition(workflow_id, (QUEUED, AWAITING, RECONCILE, STOPPED), status=CANCELLED)


@dataclass(frozen=True)
class Fence:
    workflow_id: str
    owner: str
    attempt: int


@dataclass(frozen=True)
class Claim:
    workflow: Workflow
    fence: Fence
    resume_value: str | None


class LeaseLost(Exception):
    pass


def lease_end(ttl_s: float):
    # Database clock, so workers with skewed clocks agree on expiry.
    return func.now() + func.make_interval(0, 0, 0, 0, 0, 0, ttl_s)


async def take(picked, owner: str, ttl_s: float, resume_override: str | None = None) -> Claim | None:
    # The CTE row keeps the old resume_value, because RETURNING on the UPDATE shows the cleared one.
    stmt = (
        update(Workflow)
        .where(Workflow.id == picked.c.id)
        .values(
            status=RUNNING,
            lease_owner=owner,
            lease_expires_at=lease_end(ttl_s),
            run_attempt=Workflow.run_attempt + 1,
            resume_value=None,
            updated_at=func.now(),
        )
        .returning(Workflow, picked.c.resume_value.label("old_resume_value"))
    )
    async with session() as s:
        row = (await s.execute(stmt)).first()
    if row is None:
        return None
    workflow = row[0]
    resume = resume_override if resume_override is not None else row.old_resume_value
    return Claim(workflow, Fence(workflow.id, owner, workflow.run_attempt), resume)


def runnable(allowed_from: tuple[str, ...]):
    expired = and_(Workflow.status == RUNNING, Workflow.lease_expires_at < func.now())
    return or_(Workflow.status.in_(allowed_from), expired)


async def claim_next(owner: str, ttl_s: float) -> Claim | None:
    picked = (
        select(Workflow.id, Workflow.resume_value)
        .where(runnable((QUEUED,)))
        .order_by(Workflow.updated_at)
        .limit(1)
        .with_for_update(skip_locked=True)
        .cte("picked")
    )
    return await take(picked, owner, ttl_s)


async def claim(
    workflow_id: str, owner: str, ttl_s: float, allowed_from: tuple[str, ...], resume_value: str | None = None
) -> Claim | None:
    picked = (
        select(Workflow.id, Workflow.resume_value)
        .where(Workflow.id == workflow_id, runnable(allowed_from))
        .with_for_update(skip_locked=True)
        .cte("picked")
    )
    value = strip_nul(resume_value) if resume_value is not None else None
    return await take(picked, owner, ttl_s, value)


async def heartbeat(fence: Fence, ttl_s: float) -> bool:
    stmt = (
        update(Workflow)
        .where(Workflow.id == fence.workflow_id, Workflow.lease_owner == fence.owner, Workflow.run_attempt == fence.attempt)
        .values(lease_expires_at=lease_end(ttl_s))
        .returning(Workflow.id)
    )
    async with session() as s:
        return (await s.execute(stmt)).first() is not None


async def finish(fence: Fence, status: str, error_code: str | None = None) -> bool:
    # A running row with no lease would never be reclaimable.
    if status == RUNNING:
        raise ValueError("finish cannot store running")
    stmt = (
        update(Workflow)
        .where(Workflow.id == fence.workflow_id, Workflow.lease_owner == fence.owner, Workflow.run_attempt == fence.attempt)
        .values(
            status=status,
            error_code=error_code,
            lease_owner=None,
            lease_expires_at=None,
            resume_value=None,
            updated_at=func.now(),
        )
        .returning(Workflow.id)
    )
    async with session() as s:
        return (await s.execute(stmt)).first() is not None


async def check_fence(s: AsyncSession, fence: Fence | None) -> None:
    if fence is None:
        return
    # FOR SHARE blocks a takeover until the caller's transaction ends; expiry is not checked, only the attempt.
    row = (
        await s.execute(
            select(Workflow.lease_owner, Workflow.run_attempt).where(Workflow.id == fence.workflow_id).with_for_update(read=True)
        )
    ).first()
    if row is None or row.lease_owner != fence.owner or row.run_attempt != fence.attempt:
        raise LeaseLost(f"Lease on {fence.workflow_id} is no longer held by {fence.owner}")


async def check_config_fence(config: RunnableConfig) -> None:
    async with session() as s:
        await check_fence(s, config.get("configurable", {}).get("fence"))


class FencedSaver(AsyncPostgresSaver):
    # Checked in its own short transaction before the write, so a zombie's window shrinks to milliseconds; not atomic.
    async def aput(
        self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata, new_versions: ChannelVersions
    ) -> RunnableConfig:
        await check_config_fence(config)
        return await super().aput(config, checkpoint, metadata, new_versions)

    # task_path stays in the signature: LangGraph inspects it to decide whether to pass it.
    async def aput_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = ""
    ) -> None:
        await check_config_fence(config)
        await super().aput_writes(config, writes, task_id, task_path)
