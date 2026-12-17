import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from autoflow.api import app
from autoflow.db import engine, list_workflows

# Without `with`, the lifespan doesn't run; the session `database` fixture opens the pool instead.
client = TestClient(app)


@pytest.fixture(autouse=True)
def empty_workflows(database):
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE workflows"))


def test_create_returns_plan_awaiting_approval(fake):
    r = client.post("/workflows", json={"request": "do x"})
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "awaiting approval"
    assert body["plan"] == ["research the market", "write the memo"]
    assert body["results"] == [] and body["error"] is None
    assert client.get(f"/workflows/{body['id']}").json() == body


def test_create_rejects_blank_request(fake):
    assert client.post("/workflows", json={"request": "   "}).status_code == 422
    assert list_workflows() == []


def test_planner_failure_is_reported_not_500(fake):
    fake.steps = None
    r = client.post("/workflows", json={"request": "do x"})
    assert r.status_code == 201
    assert r.json()["status"] == "stopped"
    assert "no plan" in r.json()["error"]


def test_get_unknown_workflow_is_404():
    r = client.get("/workflows/nope")
    assert r.status_code == 404 and r.json() == {"detail": "Workflow not found"}
