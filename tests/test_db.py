from uuid import uuid4

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from sqlalchemy import text

import autoflow.db
from autoflow.config import DATABASE_URL
from autoflow.db import add_workflow, engine, init_db, list_workflows, pool
from autoflow.graph import builder, graph, workflow_status
from autoflow.state import WorkflowState


@pytest.fixture(scope="module", autouse=True)
def database():
    init_db()
    yield
    pool.close()


@pytest.fixture(autouse=True)
def empty_workflows():
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE workflows"))


def test_tests_use_test_database():
    assert DATABASE_URL.endswith("/autoflow_test")


def test_init_db_twice_is_safe():
    init_db()


def test_list_workflows_newest_first():
    add_workflow("w1", "first")
    add_workflow("w2", "second")
    workflows = list_workflows()
    assert [w.id for w in workflows] == ["w2", "w1"]
    assert workflows[0].request == "second"


def test_list_workflows_respects_limit():
    for i in range(3):
        add_workflow(f"w{i}", "r")
    assert len(list_workflows(limit=2)) == 2


def test_paused_workflow_survives_restart(fake):
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    graph.invoke(WorkflowState(request="do x"), config)
    with PostgresSaver.from_conn_string(DATABASE_URL) as fresh:
        restarted = builder.compile(checkpointer=fresh)
        assert workflow_status(restarted.get_state(config)) == "awaiting approval"
        result = restarted.invoke(Command(resume="yes"), config)
    assert result["results"] == ["result 1", "result 2"]


def test_init_db_fails_fast_when_postgres_unreachable(monkeypatch):
    monkeypatch.setattr(autoflow.db, "DATABASE_URL", "postgresql://localhost:1/autoflow_test")
    with pytest.raises(psycopg.OperationalError):
        init_db()
