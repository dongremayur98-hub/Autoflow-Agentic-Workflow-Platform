from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from autoflow import ledger
from autoflow.db import session
from autoflow.models import Workflow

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


async def transition(workflow_id: str, allowed_from: tuple[str, ...], **values) -> bool:
    # Compare-and-set: the WHERE clause is the check, so only one concurrent caller sees a row come back.
    stmt = (
        update(Workflow)
        .where(Workflow.id == workflow_id, Workflow.status.in_(allowed_from))
        .values(updated_at=func.now(), **values)
        .returning(Workflow.id)
    )
    async with session() as s:
        return (await s.execute(stmt)).first() is not None


async def enqueue(workflow_id: str, allowed_from: tuple[str, ...], resume_value: str | None = None) -> bool:
    value = ledger.strip_nul(resume_value) if resume_value is not None else None
    return await transition(workflow_id, allowed_from, status=QUEUED, resume_value=value)


async def cancel(workflow_id: str) -> bool:
    return await transition(workflow_id, (QUEUED, AWAITING, RECONCILE, STOPPED), status=CANCELLED)
