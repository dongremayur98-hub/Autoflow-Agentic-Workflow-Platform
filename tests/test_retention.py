import pytest
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from autoflow import approvals, audit, ledger, runlog
from autoflow.db import engine
from autoflow.retention import purge_finished

pytestmark = pytest.mark.anyio


async def add_workflow(workflow_id: str, status: str, days_old: float) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM workflows WHERE id = :id"), {"id": workflow_id})
        await conn.execute(
            text(
                "INSERT INTO workflows (id, request, status, updated_at) "
                "VALUES (:id, 'x', :status, now() - make_interval(secs => :secs))"
            ),
            {"id": workflow_id, "status": status, "secs": days_old * 86400},
        )


async def count(table: str, column: str, value: str) -> int:
    async with engine.begin() as conn:
        return (await conn.execute(text(f"SELECT count(*) FROM {table} WHERE {column} = :v"), {"v": value})).scalar_one()


async def give_children(database, workflow_id: str) -> None:
    await ledger.begin("key-" + workflow_id, workflow_id, 0, "save", {}, True)
    await approvals.request(workflow_id, approvals.PLAN, 0, {"steps": []})
    await audit.record("test_event", workflow_id=workflow_id)
    await runlog.record("node", "plan", workflow_id=workflow_id)
    config = {"configurable": {"thread_id": workflow_id, "checkpoint_ns": ""}}
    await database.aput(config, empty_checkpoint(), {"step": -1}, {})


async def test_children_need_a_workflow_row(database):
    with pytest.raises(IntegrityError):
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO approvals (id, workflow_id, kind, payload, payload_hash, status, expires_at) "
                     "VALUES ('orphan', 'no-such', 'plan', '{}', 'h', 'pending', now())")
            )


async def test_purge_removes_old_finished_workflows_and_everything_under_them(database):
    await add_workflow("ret-old", "completed", 40)
    await give_children(database, "ret-old")
    assert await purge_finished(database, 30) >= 1
    tables = [
        ("workflows", "id"),
        ("tool_executions", "workflow_id"),
        ("approvals", "workflow_id"),
        ("run_events", "workflow_id"),
        ("checkpoints", "thread_id"),
    ]
    for table, column in tables:
        assert await count(table, column, "ret-old") == 0, table
    assert await count("audit_events", "workflow_id", "ret-old") == 1


async def test_purge_keeps_recent_and_unfinished_workflows(database):
    await add_workflow("ret-recent", "completed", 1)
    await add_workflow("ret-awaiting", "awaiting approval", 400)
    await add_workflow("ret-stopped", "stopped", 400)
    await purge_finished(database, 30)
    for workflow_id in ("ret-recent", "ret-awaiting", "ret-stopped"):
        assert await count("workflows", "id", workflow_id) == 1
