import json
from typing import Any

import pytest

from autoflow import runlog
from autoflow.api import routes
from tests.test_api import anonymous, bearer, client, create, empty_workflows, error_of, settle, wid  # noqa: F401

pytestmark = pytest.mark.anyio


async def add_llm_call(workflow_id: str, model: str, tokens: tuple[int, int] | None = (10, 5)) -> None:
    counts: dict[str, Any] = {}
    if tokens:
        counts = {"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)}
    await runlog.record("llm", model, workflow_id=workflow_id, duration_ms=3, model=model, **counts)


async def test_trace_lists_events_of_a_finished_workflow_in_order(client, wid):
    r = await client.get(f"/workflows/{wid}/trace")
    assert r.status_code == 200
    body = r.json()
    assert body["workflow_id"] == wid
    names = [e["name"] for e in body["events"] if e["kind"] == "node"]
    assert names[:2] == ["plan", "approve_plan"]
    assert set(body["events"][0]) == {"ts", "kind", "name", "status", "duration_ms", "run_attempt", "detail"}


async def test_trace_of_someone_elses_workflow_is_404(client, wid, actor_keys):
    r = await client.get(f"/workflows/{wid}/trace", headers=bearer(actor_keys["requester"]))
    assert r.status_code == 404 and error_of(r)[0] == "not_found"
    assert (await client.get(f"/workflows/{wid}/usage", headers=bearer(actor_keys["requester"]))).status_code == 404


async def test_owner_can_read_their_own_trace(client, fake, worker, actor_keys):
    mine = bearer(actor_keys["requester"])
    own = (await create(client, headers=mine))["id"]
    assert (await client.get(f"/workflows/{own}/trace", headers=mine)).status_code == 200


async def test_unknown_workflow_trace_is_404(client):
    assert (await client.get("/workflows/nope/trace")).status_code == 404


async def test_trace_requires_a_key(anonymous, wid):
    r = await anonymous.get(f"/workflows/{wid}/trace")
    assert r.status_code == 401 and error_of(r)[0] == "unauthorized"


async def test_trace_pagination_limit_and_offset(client, wid):
    everything = (await client.get(f"/workflows/{wid}/trace")).json()["events"]
    page = (await client.get(f"/workflows/{wid}/trace", params={"limit": 1, "offset": 1})).json()["events"]
    assert page == everything[1:2]


async def test_trace_limit_out_of_range_is_422(client, wid):
    for limit in (0, 1001):
        assert (await client.get(f"/workflows/{wid}/trace", params={"limit": limit})).status_code == 422


async def test_usage_has_tokens_and_null_cost_for_an_unpriced_model(client, wid, monkeypatch):
    monkeypatch.setenv("MODEL_PRICES", "{}")
    await add_llm_call(wid, "mystery", (10, 5))
    body = (await client.get(f"/workflows/{wid}/usage")).json()
    assert (body["llm_calls"], body["input_tokens"], body["output_tokens"], body["total_tokens"]) == (1, 10, 5, 15)
    assert body["cost_usd"] is None and body["by_model"]["mystery"]["cost_usd"] is None


async def test_usage_has_cost_for_a_priced_model(client, wid, monkeypatch):
    monkeypatch.setenv("MODEL_PRICES", json.dumps({"m": {"input_per_mtok": 1_000_000, "output_per_mtok": 2_000_000}}))
    await add_llm_call(wid, "m", (1, 1))
    assert (await client.get(f"/workflows/{wid}/usage")).json()["cost_usd"] == pytest.approx(3.0)


async def test_health_needs_no_key_and_touches_no_db(anonymous, monkeypatch):
    def broken():
        raise RuntimeError("no db")

    monkeypatch.setattr(routes, "session", broken, raising=False)
    r = await anonymous.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


async def test_ready_is_200_when_the_database_answers(anonymous, monkeypatch):
    monkeypatch.setattr(routes.config, "RUN_EMBEDDED_WORKER", False)
    r = await anonymous.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"database": "ok", "tools": "skipped"}}


async def test_ready_needs_the_tools_when_workers_are_embedded(anonymous, monkeypatch):
    monkeypatch.setattr(routes.config, "RUN_EMBEDDED_WORKER", True)
    monkeypatch.setattr(routes.mcp_client, "stack", None)
    r = await anonymous.get("/ready")
    assert r.status_code == 503
    assert error_of(r)[0] == "not_ready" and "tools" in r.json()["message"]


async def test_ready_is_503_with_the_error_model_when_the_database_is_down(anonymous, monkeypatch):
    async def down():
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr(routes.config, "RUN_EMBEDDED_WORKER", False)
    monkeypatch.setattr(routes, "check_database", down)
    r = await anonymous.get("/ready")
    assert r.status_code == 503
    code, message = error_of(r)
    assert code == "not_ready" and "database" in message
    assert "hunter2" not in r.text
