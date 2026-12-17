import hashlib
import json
from typing import Any, Literal

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from autoflow.db import ToolExecution, engine

STARTED = "started"
SUCCEEDED = "succeeded"
FAILED_PERMANENT = "failed_permanent"
FAILED_TRANSIENT = "failed_transient"
OUTCOME_UNKNOWN = "outcome_unknown"
SKIPPED = "skipped"
RETRY = "retry_approved"


def idempotency_key(workflow_id: str, message_id: str, index: int) -> str:
    return hashlib.sha256(f"{workflow_id}:{message_id}:{index}".encode()).hexdigest()


def strip_nul(value: Any) -> Any:
    # Postgres rejects \u0000 in jsonb and 0x00 in text, and a tool (fetch) can return either.
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [strip_nul(v) for v in value]
    if isinstance(value, dict):
        return {strip_nul(k): strip_nul(v) for k, v in value.items()}
    return value


async def begin(
    key: str, workflow_id: str, step_index: int, tool_name: str, args: dict, write: bool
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
    async with AsyncSession(engine, expire_on_commit=False) as session:
        created = (await session.execute(stmt)).scalar() is not None
        await session.commit()
        row = await session.scalar(select(ToolExecution).where(ToolExecution.idempotency_key == key))
    if row is None:
        raise RuntimeError(f"ledger row {key} vanished")
    if not created and (row.tool_name != tool_name or row.args_hash != args_hash):
        raise ValueError(f"idempotency key {key} belongs to a different call ({row.tool_name}); refusing to reuse it")
    return row, created


async def restart(key: str) -> None:
    async with AsyncSession(engine) as session:
        await session.execute(
            update(ToolExecution)
            .where(ToolExecution.idempotency_key == key)
            .values(status=STARTED, attempt=ToolExecution.attempt + 1, finished_at=None)
        )
        await session.commit()


async def finish(key: str, status: str, result: object | None = None, error: str | None = None) -> None:
    async with AsyncSession(engine) as session:
        await session.execute(
            update(ToolExecution)
            .where(ToolExecution.idempotency_key == key)
            .values(status=status, result=strip_nul(result), error=strip_nul(error), finished_at=func.now())
        )
        await session.commit()


async def unknown_for(workflow_id: str) -> list[ToolExecution]:
    async with AsyncSession(engine, expire_on_commit=False) as session:
        rows = await session.scalars(
            select(ToolExecution)
            .where(ToolExecution.workflow_id == workflow_id, ToolExecution.status == OUTCOME_UNKNOWN)
            .order_by(ToolExecution.id)
        )
        return list(rows)


async def resolve(key: str, decision: str, result: str = "") -> None:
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
    async with AsyncSession(engine) as session:
        updated = (await session.execute(stmt)).scalar() is not None
        await session.commit()
    if not updated:
        raise ValueError(f"ledger row {key} is not awaiting reconciliation")


def next_action(row: ToolExecution, created: bool, safe: bool) -> Literal["run", "reuse", "reconcile"]:
    if created or row.status == RETRY:
        return "run"
    if row.status in (SUCCEEDED, FAILED_PERMANENT, SKIPPED):
        return "reuse"
    return "run" if safe else "reconcile"
