import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from autoflow import ledger
from autoflow.db import AuditEvent, engine


def safe_label(value: object) -> str:
    # For names a caller or the model chose (a tool name, a URL path id): no markup, no newlines, bounded size.
    return re.sub(r"[^A-Za-z0-9_.-]", "", str(value))[:64]


async def record(kind: str, *, workflow_id: str | None = None, actor: str | None = None, **detail) -> None:
    async with AsyncSession(engine) as session:
        session.add(AuditEvent(kind=kind, workflow_id=workflow_id, actor=actor, detail=ledger.strip_nul(detail)))
        await session.commit()


async def events(kind: str | None = None, workflow_id: str | None = None) -> list[AuditEvent]:
    stmt = select(AuditEvent).order_by(AuditEvent.id)
    if kind is not None:
        stmt = stmt.where(AuditEvent.kind == kind)
    if workflow_id is not None:
        stmt = stmt.where(AuditEvent.workflow_id == workflow_id)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        return list((await session.scalars(stmt)).all())
