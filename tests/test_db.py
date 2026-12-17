import pytest
from sqlalchemy import text

from autoflow.config import DATABASE_URL
from autoflow.db import add_workflow, engine, init_db, list_workflows, pool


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
