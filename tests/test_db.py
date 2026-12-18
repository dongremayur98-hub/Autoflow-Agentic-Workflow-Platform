from uuid import uuid4

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError

import autoflow.db
from autoflow import workflows
from autoflow.config import DATABASE_URL, DB_POOL_SIZE
from autoflow.db import engine, init_db, pool, session
from autoflow.models import Actor
from autoflow.graph import build_graph, builder, workflow_status
from autoflow.state import WorkflowState
from tests.helpers import answer_pending

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def empty_workflows(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE workflows CASCADE"))


async def test_tests_use_test_database():
    assert DATABASE_URL.endswith("/autoflow_test")


async def test_build_graph_uses_the_given_checkpointer():
    saver = InMemorySaver()
    assert build_graph(saver).checkpointer is saver
    assert build_graph().checkpointer is None
    assert build_graph(saver) is not build_graph(saver)


async def test_init_db_twice_is_safe():
    assert isinstance(await init_db(), AsyncPostgresSaver)


async def test_list_workflows_newest_first():
    await workflows.create("w1", "first")
    await workflows.create("w2", "second")
    rows = await workflows.list_workflows()
    assert [w.id for w in rows] == ["w2", "w1"]
    assert rows[0].request == "second"


async def test_list_workflows_respects_limit():
    for i in range(3):
        await workflows.create(f"w{i}", "r")
    assert len(await workflows.list_workflows(limit=2)) == 2


async def test_paused_workflow_survives_restart(fake, app_graph):
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    await app_graph.ainvoke(WorkflowState(request="do x"), config)
    restarted = builder.compile(checkpointer=AsyncPostgresSaver(pool))
    assert workflow_status(await restarted.aget_state(config)) == "awaiting approval"
    result = await answer_pending(config, "yes", graph=restarted)
    assert result["results"] == ["result 1", "result 2"]


async def test_init_db_fails_fast_when_postgres_unreachable(monkeypatch):
    monkeypatch.setattr(autoflow.db, "DATABASE_URL", "postgresql://localhost:1/autoflow_test")
    with pytest.raises(psycopg.OperationalError):
        await init_db()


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


async def test_session_commits_on_success():
    async with session() as s:
        s.add(Actor(name="sess-ok", role="requester", key_hash="sess-ok-hash"))
    async with session() as s:
        found = await s.scalar(select(Actor).where(Actor.name == "sess-ok"))
        assert found is not None
        await s.delete(found)


async def test_session_rolls_back_on_error():
    with pytest.raises(RuntimeError):
        async with session() as s:
            s.add(Actor(name="sess-bad", role="requester", key_hash="sess-bad-hash"))
            await s.flush()
            raise RuntimeError("boom")
    async with session() as s:
        assert await s.scalar(select(Actor).where(Actor.name == "sess-bad")) is None


async def test_pools_use_the_configured_size():
    assert engine.pool.size() == DB_POOL_SIZE  # type: ignore[attr-defined]
    assert pool.max_size == DB_POOL_SIZE
