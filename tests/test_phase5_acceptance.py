import asyncio
import json
import logging

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from sqlalchemy import text

import autoflow.config
from autoflow import audit, mcp_client, runlog
from autoflow import worker as worker_module
from autoflow.api import routes
from autoflow.db import engine
from autoflow.observability import JsonFormatter
from tests.test_api import anonymous, bearer, client, create, decided, empty_workflows  # noqa: F401

pytestmark = pytest.mark.anyio

KEY = "gsk_phase5secretkey000"
PASSWORD = "dbpass-s3cret-xyz"
DB_URL = f"postgresql://app:{PASSWORD}@db.internal:5432/autoflow"


async def stored_text() -> str:
    async with engine.connect() as conn:
        events = (await conn.execute(text("SELECT detail::text, name, kind FROM run_events"))).all()
        audit_rows = (await conn.execute(text("SELECT detail::text, kind, actor FROM audit_events"))).all()
    return json.dumps([list(map(str, row)) for row in [*events, *audit_rows]])


async def test_secrets_never_reach_logs_errors_or_responses(client, anonymous, actor_keys, fake, fake_tools, worker, monkeypatch, caplog):
    admin_key = actor_keys["admin"]
    secrets = [KEY, PASSWORD, admin_key]
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    caplog.set_level(logging.INFO)
    caplog.handler.setFormatter(JsonFormatter())
    seen: list[str] = []

    def collect(response):
        seen.append(response.text + json.dumps(dict(response.headers)))
        return response

    def leak() -> str:
        """Fails with everything a bad day could put in an error."""
        raise RuntimeError(f"connect {DB_URL} failed; header Authorization: Bearer {admin_key}; key {KEY}")

    monkeypatch.setattr(mcp_client, "tools", [*mcp_client.tools, StructuredTool.from_function(leak, metadata={"readOnlyHint": True})])

    # 1. the model call fails with the key in its error text (transient, so it is retried)
    fake.failures = [RuntimeError(f"401 invalid api key {KEY}")]
    stopped = await create(client, "first")
    collect(await client.get(f"/workflows/{stopped['id']}"))
    # 2. a tool fails with the URL, a bearer token and the key
    fake.replies = [AIMessage(content="", tool_calls=[{"name": "leak", "args": {}, "id": "c1"}])]
    leaky = await create(client, "second")
    await decided(client, leaky["id"])
    for workflow_id in (stopped["id"], leaky["id"]):
        for suffix in ("", "/trace", "/usage"):
            collect(await client.get(f"/workflows/{workflow_id}{suffix}"))
    # 3. bad requests: wrong key, invalid body with a secret in it
    collect(await anonymous.get("/workflows", headers=bearer(admin_key + "x")))
    collect(await client.post("/workflows", json={"request": 5, "token": KEY}))
    collect(await client.post("/workflows", content=f"not json {KEY}", headers={"Content-Type": "application/json"}))
    # 4. readiness failing with the password in the driver's error
    async def down():
        raise RuntimeError(f"connection to {DB_URL} refused")

    monkeypatch.setattr(routes, "check_database", down)
    monkeypatch.setattr(autoflow.config, "RUN_EMBEDDED_WORKER", False)
    collect(await anonymous.get("/ready"))
    # 5. a worker iteration that dies with every secret in the exception
    async def dies(graph, owner):
        raise RuntimeError(f"{DB_URL} Bearer {admin_key} {KEY}")

    monkeypatch.setattr(worker_module, "run_once", dies)
    monkeypatch.setattr(autoflow.config, "WORKER_POLL_SECONDS", 0.01)
    stop = asyncio.Event()
    task = asyncio.create_task(worker_module.work_loop(client._transport.app.state.graph, "w", stop))  # type: ignore[attr-defined]
    await asyncio.sleep(0.1)
    stop.set()
    await task

    # What the model is sent counts too: a real model may quote a tool error back into its answer.
    everything = "\n".join([*seen, caplog.text, await stored_text(), str(fake.messages_seen)])
    assert "worker iteration failed" in caplog.text
    for secret in secrets:
        assert secret not in everything, secret


async def test_every_run_event_kind_appears_for_a_run_with_a_retry_and_an_approval(client, fake, fake_tools, worker):
    fake.failures = [ConnectionError("blip"), None]
    fake.replies = [AIMessage(content="", tool_calls=[{"name": "save", "args": {"text": "x"}, "id": "c1"}])]
    wid = (await create(client, "do x"))["id"]
    await decided(client, wid)  # the plan
    finished = await decided(client, wid)  # the write
    assert finished["status"] == "completed"
    events = (await client.get(f"/workflows/{wid}/trace")).json()["events"]
    kinds = {e["kind"] for e in events}
    assert {"node", "retry", "approval", "tool"} <= kinds
    assert all(e["duration_ms"] is not None for e in events if e["kind"] in ("node", "tool"))
    assert all(e["run_attempt"] >= 1 for e in events)
    assert {e["name"] for e in events if e["kind"] == "approval"} == {"plan", "tool_batch"}
    assert all(e.workflow_id == wid for e in await runlog.events(wid))
    decisions = await audit.events("approval_decided", workflow_id=wid)
    assert len(decisions) == 2
