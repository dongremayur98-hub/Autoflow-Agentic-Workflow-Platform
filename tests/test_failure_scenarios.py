from uuid import uuid4

import psycopg
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from sqlalchemy import select

import autoflow.mcp_client
from autoflow import audit, service, workflows
from autoflow.config import DATABASE_URL
from autoflow.db import session
from autoflow.graph import config_for, workflow_status
from autoflow.models import ToolExecution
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
