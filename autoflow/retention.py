import asyncio
import sys

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import delete, func, select

from autoflow.db import close_db, init_db, session
from autoflow.models import RunEvent, Workflow
from autoflow.workflows import TERMINAL


async def purge_finished(checkpointer: AsyncPostgresSaver, older_than_days: float) -> int:
    cutoff = func.now() - func.make_interval(0, 0, 0, 0, 0, 0, older_than_days * 86400)
    async with session() as s:
        ids = list(await s.scalars(select(Workflow.id).where(Workflow.status.in_(TERMINAL), Workflow.updated_at < cutoff)))
    # Checkpoints first: a crash leaves the rows, so a rerun finishes the job.
    for workflow_id in ids:
        await checkpointer.adelete_thread(workflow_id)
    async with session() as s:
        # Cascades to tool_executions and approvals; audit_events has no FK and is kept.
        # run_events has no FK (an event write must never fail a run), so it is deleted here.
        await s.execute(delete(RunEvent).where(RunEvent.workflow_id.in_(ids)))
        await s.execute(delete(Workflow).where(Workflow.id.in_(ids), Workflow.status.in_(TERMINAL)))
    return len(ids)


async def main(days: float) -> None:
    checkpointer = await init_db()
    try:
        print(f"Deleted {await purge_finished(checkpointer, days)} finished workflows older than {days} days.")
    finally:
        await close_db()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m autoflow.retention <days>")
    asyncio.run(main(float(sys.argv[1])))
