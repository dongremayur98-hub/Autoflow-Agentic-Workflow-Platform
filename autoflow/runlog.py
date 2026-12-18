import logging

from sqlalchemy import select

from autoflow import observability
from autoflow.db import session
from autoflow.models import RunEvent
from autoflow.nul import strip_nul

log = logging.getLogger("autoflow.runlog")


def clean(value: object) -> object:
    if isinstance(value, str):
        return observability.redact(value)
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


async def record(
    kind: str,
    name: str,
    *,
    status: str = "ok",
    duration_ms: int | None = None,
    workflow_id: str | None = None,
    run_attempt: int | None = None,
    **detail,
) -> None:
    context = observability.current()
    try:
        async with session() as s:
            s.add(
                RunEvent(
                    kind=kind,
                    name=name,
                    status=status,
                    duration_ms=duration_ms,
                    workflow_id=workflow_id or context.get("workflow_id"),
                    run_attempt=run_attempt if run_attempt is not None else context.get("run_attempt"),
                    detail=strip_nul(clean(detail)),
                )
            )
    except Exception as e:
        # Class only: the message can carry SQL parameters. A trace must never fail the run it describes.
        log.warning("run event dropped (%s)", type(e).__name__)


async def events(workflow_id: str, limit: int = 500, offset: int = 0) -> list[RunEvent]:
    stmt = select(RunEvent).where(RunEvent.workflow_id == workflow_id).order_by(RunEvent.id).limit(limit).offset(offset)
    async with session() as s:
        return list((await s.scalars(stmt)).all())
