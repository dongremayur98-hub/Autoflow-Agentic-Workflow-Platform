from uuid import uuid4

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

import autoflow.db
from autoflow.config import DATABASE_URL
from autoflow.db import add_workflow, engine, init_db, list_workflows, pool
from autoflow.graph import builder, graph, workflow_status
from autoflow.state import WorkflowState
from tests.helpers import answer_pending

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def empty_workflows(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows"))


async def test_tests_use_test_database():
    assert DATABASE_URL.endswith("/autoflow_test")


async def test_init_db_twice_is_safe():
    await init_db(graph)


async def test_list_workflows_newest_first():
    await add_workflow("w1", "first")
    await add_workflow("w2", "second")
    workflows = await list_workflows()
    assert [w.id for w in workflows] == ["w2", "w1"]
    assert workflows[0].request == "second"


async def test_list_workflows_respects_limit():
    for i in range(3):
        await add_workflow(f"w{i}", "r")
    assert len(await list_workflows(limit=2)) == 2


async def test_paused_workflow_survives_restart(fake):
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    await graph.ainvoke(WorkflowState(request="do x"), config)
    restarted = builder.compile(checkpointer=AsyncPostgresSaver(pool))
    assert workflow_status(await restarted.aget_state(config)) == "awaiting approval"
    result = await answer_pending(config, "yes", graph=restarted)
    assert result["results"] == ["result 1", "result 2"]


async def test_init_db_fails_fast_when_postgres_unreachable(monkeypatch):
    monkeypatch.setattr(autoflow.db, "DATABASE_URL", "postgresql://localhost:1/autoflow_test")
    with pytest.raises(psycopg.OperationalError):
        await init_db(graph)


async def test_check_schema_names_the_fix_when_behind(monkeypatch):
    monkeypatch.setattr(autoflow.db, "head_revision", lambda: "zzz")
    with pytest.raises(autoflow.db.SchemaOutOfDate, match="alembic upgrade head"):
        await autoflow.db.check_schema()


async def test_database_errors_do_not_leak_parameters(database):
    secret = '{"a": "\\u0000 top-secret"}'
    with pytest.raises(DBAPIError) as caught:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT CAST(:v AS jsonb)"), {"v": secret})
    assert "top-secret" not in str(caught.value)
