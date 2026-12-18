import hashlib
import json
from typing import Literal

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from autoflow import workflows
from autoflow.db import session
from autoflow.models import ToolExecution
from autoflow.nul import strip_nul
from autoflow.workflows import Fence

STARTED = "started"
SUCCEEDED = "succeeded"
FAILED_PERMANENT = "failed_permanent"
FAILED_TRANSIENT = "failed_transient"
OUTCOME_UNKNOWN = "outcome_unknown"
SKIPPED = "skipped"
RETRY = "retry_approved"


def idempotency_key(workflow_id: str, message_id: str, index: int) -> str:
    return hashlib.sha256(f"{workflow_id}:{message_id}:{index}".encode()).hexdigest()


async def begin(
    key: str,
    workflow_id: str,
    step_index: int,
    tool_name: str,
    args: dict,
    write: bool,
    fence: Fence | None = None,
) -> tuple[ToolExecution, bool]:
    args = strip_nul(args)
    args_hash = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
    stmt = (
        insert(ToolExecution)
        .values(
            workflow_id=workflow_id,
            idempotency_key=key,
            step_index=step_index,
            tool_name=tool_name,
            args_hash=args_hash,
            args=args,
            write=write,
            status=STARTED,
        )
        .on_conflict_do_nothing(index_elements=["idempotency_key"])
        .returning(ToolExecution.id)
    )
    async with session() as s:
        await workflows.check_fence(s, fence)
        created = (await s.execute(stmt)).scalar() is not None
    async with session() as s:
        row = await s.scalar(select(ToolExecution).where(ToolExecution.idempotency_key == key))
    if row is None:
        raise RuntimeError(f"ledger row {key} vanished")
    if not created and (row.tool_name != tool_name or row.args_hash != args_hash):
        raise ValueError(f"idempotency key {key} belongs to a different call ({row.tool_name}); refusing to reuse it")
    return row, created


async def restart(key: str, expected: str, fence: Fence | None = None) -> ToolExecution | None:
    stmt = (
        update(ToolExecution)
        .where(ToolExecution.idempotency_key == key, ToolExecution.status == expected)
        .values(status=STARTED, attempt=ToolExecution.attempt + 1, finished_at=None)
        .returning(ToolExecution)
        .execution_options(synchronize_session=False)
    )
    async with session() as s:
        await workflows.check_fence(s, fence)
        return (await s.execute(stmt)).scalars().first()


async def finish(
    key: str, status: str, result: object | None = None, error: str | None = None, fence: Fence | None = None
) -> None:
    async with session() as s:
        await workflows.check_fence(s, fence)
        await s.execute(
            update(ToolExecution)
            .where(ToolExecution.idempotency_key == key)
            .values(status=status, result=strip_nul(result), error=strip_nul(error), finished_at=func.now())
        )


async def unknown_for(workflow_id: str) -> list[ToolExecution]:
    async with session() as s:
        rows = await s.scalars(
            select(ToolExecution)
            .where(ToolExecution.workflow_id == workflow_id, ToolExecution.status == OUTCOME_UNKNOWN)
            .order_by(ToolExecution.id)
        )
        return list(rows)


async def resolve(key: str, decision: str, result: str = "", fence: Fence | None = None) -> None:
    if decision == "retry":
        values = {"status": RETRY}
    elif decision == "done":
        values = {"status": SUCCEEDED, "result": strip_nul(result), "finished_at": func.now()}
    elif decision == "skip":
        values = {"status": SKIPPED}
    else:
        raise ValueError(f"unknown decision: {decision}")
    # Only a human's answer about an unknown outcome may change a row here; a stray call must not flip a finished one.
    stmt = (
        update(ToolExecution)
        .where(ToolExecution.idempotency_key == key, ToolExecution.status == OUTCOME_UNKNOWN)
        .values(**values)
        .returning(ToolExecution.id)
    )
    async with session() as s:
        await workflows.check_fence(s, fence)
        updated = (await s.execute(stmt)).scalar() is not None
    if not updated:
        raise ValueError(f"ledger row {key} is not awaiting reconciliation")


def next_action(row: ToolExecution, created: bool, safe: bool) -> Literal["run", "reuse", "reconcile"]:
    if created or row.status == RETRY:
        return "run"
    if row.status in (SUCCEEDED, FAILED_PERMANENT, SKIPPED):
        return "reuse"
    return "run" if safe else "reconcile"
