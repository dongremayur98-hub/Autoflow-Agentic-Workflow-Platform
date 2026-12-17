import threading
from concurrent.futures import Future, ThreadPoolExecutor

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


@pytest.fixture
def wid(fake):
    return client.post("/workflows", json={"request": "do x"}).json()["id"]


def test_yes_runs_every_step(wid):
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert r.json()["status"] == "completed"
    assert r.json()["results"] == ["result 1", "result 2"]


def test_no_rejects(wid):
    assert client.post(f"/workflows/{wid}/answer", json={"answer": "n"}).json()["status"] == "rejected"


def test_feedback_replans_and_waits_again(wid, fake):
    fake.steps = ["new step"]
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "shorter please"})
    assert r.json()["status"] == "awaiting approval" and r.json()["plan"] == ["new step"]
    assert "shorter please" in fake.plan_prompts[-1]


def test_answer_after_completion_is_409(wid):
    client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert r.status_code == 409
    assert r.json() == {"detail": "Workflow is completed, not awaiting approval"}


def test_answer_unknown_workflow_is_404(fake):
    assert client.post("/workflows/nope/answer", json={"answer": "yes"}).status_code == 404


def test_blank_answer_is_422(wid):
    assert client.post(f"/workflows/{wid}/answer", json={"answer": " "}).status_code == 422


def test_llm_error_mid_execution_is_reported(wid, fake):
    fake.fail_on_step = RuntimeError
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert r.status_code == 200
    assert r.json()["status"] == "stopped" and r.json()["error"] == "LLM unavailable"


def test_list_newest_first_with_status(fake):
    first = client.post("/workflows", json={"request": "first"}).json()["id"]
    second = client.post("/workflows", json={"request": "second"}).json()["id"]
    client.post(f"/workflows/{first}/answer", json={"answer": "yes"})
    rows = client.get("/workflows").json()
    assert [(w["id"], w["status"]) for w in rows] == [(second, "awaiting approval"), (first, "completed")]


def approve_and_hold(wid, fake, monkeypatch) -> tuple[Future, threading.Event]:
    started, release = threading.Event(), threading.Event()
    real_invoke = fake.invoke

    def slow_invoke(prompt):
        started.set()
        release.wait(5)
        return real_invoke(prompt)

    monkeypatch.setattr(fake, "invoke", slow_invoke)
    first = ThreadPoolExecutor(1).submit(client.post, f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert started.wait(5)
    return first, release


def test_second_answer_while_running_is_409(wid, fake, monkeypatch):
    first, release = approve_and_hold(wid, fake, monkeypatch)
    second = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    release.set()
    assert second.status_code == 409
    assert second.json() == {"detail": "Workflow is running, not awaiting approval"}
    assert first.result().json()["status"] == "completed"
    assert len(fake.step_prompts) == 2


def test_running_workflow_reads_as_running(wid, fake, monkeypatch):
    first, release = approve_and_hold(wid, fake, monkeypatch)
    one = client.get(f"/workflows/{wid}").json()["status"]
    listed = client.get("/workflows").json()[0]["status"]
    release.set()
    assert (one, listed) == ("running", "running")
    assert first.result().json()["status"] == "completed"
