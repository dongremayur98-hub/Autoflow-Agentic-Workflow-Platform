import json
import logging

import pytest

from autoflow import service, workflows
from autoflow import worker as worker_module
from autoflow.observability import JsonFormatter
from tests.test_api import bearer, client, create, empty_workflows  # noqa: F401

pytestmark = pytest.mark.anyio


@pytest.fixture
def json_logs(caplog):
    caplog.set_level(logging.INFO)
    caplog.handler.setFormatter(JsonFormatter())

    def lines(logger: str | None = None) -> list[dict]:
        found = [json.loads(line) for line in caplog.text.splitlines() if line.startswith("{")]
        return [f for f in found if logger is None or f["logger"] == logger]

    return lines


async def test_request_log_has_request_id_status_and_duration(client, json_logs):
    r = await client.get("/workflows")
    (line,) = json_logs("autoflow.request")
    assert line["request_id"] == r.headers["X-Request-ID"]
    assert line["status"] == 200
    assert line["method"] == "GET"
    assert line["duration_ms"] >= 0


async def test_request_log_names_the_route_not_the_query(client, json_logs):
    await client.get("/workflows/abc?wait=1&token=secret123")
    (line,) = json_logs("autoflow.request")
    assert line["path"] == "/workflows/{workflow_id}"
    assert "secret123" not in json.dumps(line)


async def test_authenticated_request_logs_the_actor_name_not_the_key(client, json_logs, actor_keys):
    await client.get("/workflows")
    (line,) = json_logs("autoflow.request")
    assert line["actor"] == "admin"
    assert actor_keys["admin"] not in json.dumps(line)


async def test_run_logs_carry_workflow_id_and_run_attempt(empty_workflows, fake, fake_tools, app_graph, json_logs):
    await workflows.create("w-log", "do x")
    await service.run_now(app_graph, "w-log", "t", allowed_from=(workflows.QUEUED,))
    lines = json_logs("autoflow.service")
    assert lines
    assert all(line["workflow_id"] == "w-log" and line["run_attempt"] == 1 for line in lines)


async def test_a_failing_worker_iteration_is_logged_and_the_loop_survives(app_graph, monkeypatch, json_logs):
    import asyncio

    import autoflow.config

    calls = []

    async def boom(graph, owner):
        calls.append(1)
        raise RuntimeError("bad key gsk_supersecretvalue123")

    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecretvalue123")
    monkeypatch.setattr(autoflow.config, "WORKER_POLL_SECONDS", 0.01)
    monkeypatch.setattr(worker_module, "run_once", boom)
    stop = asyncio.Event()
    task = asyncio.create_task(worker_module.work_loop(app_graph, "w", stop))
    while len(calls) < 2:
        await asyncio.sleep(0.01)
    stop.set()
    await task
    errors = [line for line in json_logs("autoflow.worker") if line["level"] == "ERROR"]
    assert len(errors) >= 2
    assert "gsk_supersecretvalue123" not in json.dumps(errors)


async def test_lease_lost_is_logged(empty_workflows, fake, app_graph, json_logs):
    class LosingPlanner:
        async def ainvoke(self, prompt):
            raise workflows.LeaseLost("gone")

    fake.with_structured_output = lambda schema, **kw: LosingPlanner()
    await workflows.create("w-lease", "x")
    assert await service.run_now(app_graph, "w-lease", "t", allowed_from=(workflows.QUEUED,)) is None
    warnings = [line for line in json_logs("autoflow.service") if line["level"] == "WARNING"]
    assert any("lease" in line["message"] and line["workflow_id"] == "w-lease" for line in warnings)
