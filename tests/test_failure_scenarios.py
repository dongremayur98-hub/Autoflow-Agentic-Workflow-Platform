import asyncio
import json
import sys
from uuid import uuid4

import psycopg
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from sqlalchemy import select

import autoflow.mcp_client
from autoflow import audit, execution, runlog, service, workflows
from autoflow.config import DATABASE_URL
from autoflow.db import session
from autoflow.graph import config_for, workflow_status
from autoflow.mcp_client import close_tools, connect_tools
from autoflow.models import ToolExecution
from autoflow.observability import bind
from autoflow.tools import find_tool
from tests.conftest import empty_ledger
from tests.helpers import answer_pending

pytestmark = pytest.mark.anyio


async def kill_all_other_connections() -> None:
    async with await psycopg.AsyncConnection.connect(DATABASE_URL, autocommit=True) as conn:
        await conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )


async def ledger_rows(workflow_id: str) -> list[ToolExecution]:
    async with session() as s:
        return list(await s.scalars(select(ToolExecution).where(ToolExecution.workflow_id == workflow_id)))


async def start(app_graph, workflow_id: str) -> None:
    await workflows.create(workflow_id, "do x")
    assert await service.run_now(app_graph, workflow_id, "t", allowed_from=(workflows.QUEUED,)) == workflows.AWAITING


async def test_workflow_survives_all_database_connections_being_killed(fake, fake_tools, app_graph):
    workflow_id = f"w-{uuid4().hex[:8]}"
    fake.replies = [AIMessage(content="", tool_calls=[{"name": "save", "args": {"text": "x"}, "id": "c1"}])]
    await start(app_graph, workflow_id)
    config = config_for(workflow_id)
    await answer_pending(config, "yes")  # the plan; now the write waits for approval
    assert workflow_status(await app_graph.aget_state(config)) == "awaiting approval"

    await kill_all_other_connections()
    await answer_pending(config, "yes")

    assert workflow_status(await app_graph.aget_state(config)) == "completed"
    assert fake_tools == [("save", {"text": "x"})]
    assert [r.status for r in await ledger_rows(workflow_id)] == ["succeeded"]
    assert await audit.events("run_failed", workflow_id=workflow_id) == []


async def test_killing_connections_during_a_tool_call_still_finishes_the_run(fake, fake_tools, app_graph, monkeypatch):
    workflow_id = f"w-{uuid4().hex[:8]}"
    runs = []

    async def killer() -> str:
        """Kills every database connection, then answers."""
        runs.append(1)
        await kill_all_other_connections()
        return "done"

    tool = StructuredTool.from_function(coroutine=killer, metadata={"readOnlyHint": True})
    monkeypatch.setattr(autoflow.mcp_client, "tools", [*autoflow.mcp_client.tools, tool])
    fake.replies = [AIMessage(content="", tool_calls=[{"name": "killer", "args": {}, "id": "c1"}])]
    await start(app_graph, workflow_id)
    config = config_for(workflow_id)
    await answer_pending(config, "yes")

    assert workflow_status(await app_graph.aget_state(config)) == "completed"
    assert runs == [1]
    assert [(r.tool_name, r.status) for r in await ledger_rows(workflow_id)] == [("killer", "succeeded")]


# --- an MCP server process dying mid-call (no reconnect is built: a restart is the recovery) ---


@pytest.fixture
async def crashing_config(tmp_path, database):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({
        "crashing": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["tests/crashing_server.py"],
            "policy": {"tools": {
                "echo": {"class": "read"},
                "die_read": {"class": "read"},
                "die_write": {"class": "write"},
            }},
        }
    }))
    await empty_ledger()
    yield path
    await close_tools()


def call_once(name: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "c1"}])


async def test_killed_mcp_server_during_a_read_is_a_transient_failure_not_a_hang(fake, crashing_config, app_graph, monkeypatch):
    monkeypatch.setattr(execution, "BACKOFF_BASE", 0.01)
    await connect_tools(crashing_config)
    workflow_id = f"w-{uuid4().hex[:8]}"
    fake.replies = [call_once("die_read")]
    await start(app_graph, workflow_id)
    config = config_for(workflow_id)
    # The service binds this for real runs; here the graph is driven directly.
    with bind(workflow_id=workflow_id):
        await asyncio.wait_for(answer_pending(config, "yes"), 30)

    assert [(r.tool_name, r.status) for r in await ledger_rows(workflow_id)] == [("die_read", "failed_transient")]
    tool_events = [e for e in await runlog.events(workflow_id) if e.kind == "tool"]
    assert tool_events and all(e.status == "error" and e.detail["classification"] == "transient" for e in tool_events)
    assert workflow_status(await app_graph.aget_state(config)) == "completed"


async def test_killed_mcp_server_during_a_write_is_outcome_unknown(fake, crashing_config, app_graph):
    await connect_tools(crashing_config)
    workflow_id = f"w-{uuid4().hex[:8]}"
    fake.replies = [call_once("die_write")]
    await start(app_graph, workflow_id)
    config = config_for(workflow_id)
    await answer_pending(config, "yes")  # the plan
    await asyncio.wait_for(answer_pending(config, "yes"), 30)  # the write

    assert [(r.tool_name, r.status, r.attempt) for r in await ledger_rows(workflow_id)] == [("die_write", "outcome_unknown", 1)]
    assert workflow_status(await app_graph.aget_state(config)) == "needs reconciliation"


async def test_restarting_the_tools_after_the_server_died_recovers_a_new_run(fake, crashing_config, app_graph, monkeypatch):
    monkeypatch.setattr(execution, "BACKOFF_BASE", 0.01)
    await connect_tools(crashing_config)
    died = find_tool("die_read")
    assert died is not None
    with pytest.raises(Exception):
        await died.ainvoke({})
    await close_tools()
    await connect_tools(crashing_config)
    echo = find_tool("echo")
    assert echo is not None
    assert "hi" in str(await echo.ainvoke({"text": "hi"}))
