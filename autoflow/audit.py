import re

from sqlalchemy import select

from autoflow import ledger
from autoflow.db import session
from autoflow.models import AuditEvent


def safe_label(value: object) -> str:
    # For names a caller or the model chose (a tool name, a URL path id): no markup, no newlines, bounded size.
    return re.sub(r"[^A-Za-z0-9_.-]", "", str(value))[:64]


async def record(kind: str, *, workflow_id: str | None = None, actor: str | None = None, **detail) -> None:
    async with session() as s:
        s.add(AuditEvent(kind=kind, workflow_id=workflow_id, actor=actor, detail=ledger.strip_nul(detail)))


async def events(kind: str | None = None, workflow_id: str | None = None) -> list[AuditEvent]:
    stmt = select(AuditEvent).order_by(AuditEvent.id)
    if kind is not None:
        stmt = stmt.where(AuditEvent.kind == kind)
    if workflow_id is not None:
        stmt = stmt.where(AuditEvent.workflow_id == workflow_id)
    async with session() as s:
        return list((await s.scalars(stmt)).all())
