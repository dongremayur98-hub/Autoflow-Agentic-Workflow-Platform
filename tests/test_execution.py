import asyncio
from typing import cast

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import autoflow.config
from autoflow import execution, ledger, mcp_client
from autoflow.db import ToolExecution, engine
from autoflow.execution import classify, execute_call, stored_message
from autoflow.tools import find_tool, is_safe_to_repeat

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(execution, "TOOL_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(execution, "BACKOFF_BASE", 0.001)


@pytest.fixture
def short_timeout(monkeypatch):
    monkeypatch.setattr(execution, "TOOL_TIMEOUT_SECONDS", 0.05)


async def run(name: str, args: dict, key: str, safe: bool):
    tool = find_tool(name)
    assert tool is not None
    call = {"type": "tool_call", "name": name, "args": args, "id": "call_1"}
    await ledger.begin(key, "w1", 0, name, args, not safe)
    return call, await execute_call(tool, cast(dict, call), key, safe)  # type: ignore[arg-type]


async def row_for(key: str) -> ToolExecution:
    async with AsyncSession(engine) as session:
        row = await session.scalar(select(ToolExecution).where(ToolExecution.idempotency_key == key))
    assert row is not None
    return row


@pytest.mark.parametrize(
    "exc",
    [TimeoutError(), ConnectionError(), McpError(ErrorData(code=408, message="timed out")),
     McpError(ErrorData(code=-32000, message="Connection closed"))],
)
def test_classify_transient(exc):
    assert classify(exc) == "transient"


@pytest.mark.parametrize(
    "exc",
    [RuntimeError(), ValueError(), ToolException("bad"), McpError(ErrorData(code=-32602, message="invalid params"))],
)
def test_classify_permanent(exc):
    assert classify(exc) == "permanent"


async def test_success_is_recorded_and_returned(ledger_tools):
    _, result = await run("lookup", {"q": "a"}, "k1", True)
    assert result.status == ledger.SUCCEEDED
    assert result.message.content == "found a"
    assert result.message.status == "success"
    row = await row_for("k1")
    assert (row.status, row.result) == (ledger.SUCCEEDED, "found a")


async def test_content_blocks_round_trip(ledger_tools):
    call, result = await run("rich", {}, "k1", True)
    row = await row_for("k1")
    assert isinstance(row.result, list)
    assert stored_message(row, cast(dict, call)).content == result.message.content  # type: ignore[arg-type]
    assert stored_message(row, cast(dict, call)).tool_call_id == "call_1"  # type: ignore[arg-type]


async def test_transient_read_is_retried_then_succeeds(ledger_tools):
    ledger_tools.fail_first = 2
    _, result = await run("flaky_lookup", {"q": "a"}, "k1", True)
    assert result.status == ledger.SUCCEEDED
    assert ledger_tools.invocations["flaky_lookup"] == 3
    assert (await row_for("k1")).attempt == 1


async def test_retry_delays_grow(ledger_tools, monkeypatch):
    real_sleep, delays = asyncio.sleep, []

    async def record(seconds):
        delays.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(execution, "BACKOFF_BASE", 1.0)
    monkeypatch.setattr(execution.asyncio, "sleep", record)
    ledger_tools.fail_first = 2
    await run("flaky_lookup", {"q": "a"}, "k1", True)
    assert len(delays) == 2
    assert 1.0 <= delays[0] <= 1.5
    assert 2.0 <= delays[1] <= 3.0


async def test_transient_read_that_never_recovers_is_failed_transient(ledger_tools):
    ledger_tools.fail_first = 99
    _, result = await run("flaky_lookup", {"q": "a"}, "k1", True)
    assert result.status == ledger.FAILED_TRANSIENT
    assert ledger_tools.invocations["flaky_lookup"] == 3
    assert result.message.status == "error"
    assert str(result.message.content).startswith("Tool failed:")
    assert (await row_for("k1")).status == ledger.FAILED_TRANSIENT


async def test_permanent_error_is_not_retried(ledger_tools, monkeypatch):
    count = 0

    async def broken(q: str) -> str:
        nonlocal count
        count += 1
        raise RuntimeError("bad input")

    tool = StructuredTool.from_function(
        coroutine=broken, name="broken", description="Broken.", metadata={"readOnlyHint": True}
    )
    monkeypatch.setattr(mcp_client, "tools", [*mcp_client.tools, tool])
    _, result = await run("broken", {"q": "a"}, "k1", True)
    assert count == 1
    assert result.status == ledger.FAILED_PERMANENT
    row = await row_for("k1")
    assert (row.status, row.error) == (ledger.FAILED_PERMANENT, "RuntimeError: bad input")


class ErrorSpy:
    name = "reports"

    def __init__(self):
        self.invocations = 0

    async def ainvoke(self, call):
        self.invocations += 1
        # The MCP adapter returns a status="error" message for server-side tool errors instead of raising.
        blocks: list[str | dict] = [{"type": "text", "text": "No note with id 9"}]
        return ToolMessage(content=blocks, tool_call_id=call["id"], status="error")


async def test_server_reported_error_message_is_permanent(ledger_tools):
    spy = ErrorSpy()
    await ledger.begin("k1", "w1", 0, "reports", {}, False)
    call = {"type": "tool_call", "name": "reports", "args": {}, "id": "c"}
    result = await execute_call(cast(BaseTool, spy), call, "k1", True)  # type: ignore[arg-type]
    assert (result.status, spy.invocations) == (ledger.FAILED_PERMANENT, 1)
    assert "No note with id 9" in str(result.message.content)
    assert (await row_for("k1")).error == "No note with id 9"


async def test_timeout_after_write_side_effect_is_outcome_unknown(ledger_tools, short_timeout):
    _, result = await run("slow_save", {"text": "hi"}, "k1", False)
    assert ledger_tools.calls == [("slow_save", {"text": "hi"})]
    assert result.status == ledger.OUTCOME_UNKNOWN
    assert ledger_tools.invocations["slow_save"] == 1
    assert "unknown" in str(result.message.content).lower()
    assert "timed out after 0.05 seconds" in str(result.message.content)
    assert result.message.status == "error"
    assert (await row_for("k1")).status == ledger.OUTCOME_UNKNOWN


async def test_idempotent_write_that_always_times_out_says_the_result_is_unknown(ledger_tools, short_timeout, monkeypatch):
    async def stuck(text: str, idempotency_key: str) -> str:
        await asyncio.sleep(5)
        return "saved"

    tool = StructuredTool.from_function(coroutine=stuck, name="stuck", description="Stuck save.")
    monkeypatch.setattr(mcp_client, "tools", [*mcp_client.tools, tool])
    monkeypatch.setattr(mcp_client, "idempotent", {*mcp_client.idempotent, "stuck"})
    _, result = await run("stuck", {"text": "hi"}, "k1", True)
    assert result.status == ledger.FAILED_TRANSIENT
    assert str(result.message.content) == (
        "Tool failed: timed out after 0.05 seconds. The result is unknown: the action may or may not have been done."
    )


async def test_timeout_of_idempotent_write_is_retried_with_the_same_key(ledger_tools, short_timeout):
    ledger_tools.slow_first = True
    _, result = await run("save_once", {"text": "hi"}, "k1", True)
    assert result.status == ledger.SUCCEEDED
    assert ledger_tools.keys_received == ["k1", "k1"]
    assert ledger_tools.calls == [("save_once", {"text": "hi"})]


class Spy:
    def __init__(self, name: str):
        self.name = name
        self.seen: list[dict] = []

    async def ainvoke(self, call):
        self.seen.append(call["args"])
        return ToolMessage(content="ok", tool_call_id=call["id"])


async def test_idempotency_key_is_injected_only_for_tools_that_accept_it(ledger_tools):
    plain, accepting = Spy("save"), Spy("save_once")
    for spy, key in ((plain, "k1"), (accepting, "k2")):
        await ledger.begin(key, "w1", 0, spy.name, {"text": "hi"}, True)
        call = {"type": "tool_call", "name": spy.name, "args": {"text": "hi"}, "id": "c"}
        await execute_call(cast(BaseTool, spy), call, key, False)  # type: ignore[arg-type]
    assert plain.seen == [{"text": "hi"}]
    assert accepting.seen == [{"text": "hi", "idempotency_key": "k2"}]


async def test_is_safe_to_repeat(ledger_tools):
    flags = {t.name: is_safe_to_repeat(t) for t in mcp_client.tools}
    assert flags["lookup"] is True
    assert flags["save"] is False
    assert flags["save_once"] is True


def test_hide_idempotency_key_removes_it_from_the_schema(monkeypatch):
    monkeypatch.setattr(mcp_client, "idempotent", set())
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}, "idempotency_key": {"type": "string"}},
        "required": ["text", "idempotency_key"],
    }
    tool = StructuredTool(name="save_once", description="d", args_schema=schema, coroutine=_noop)
    other = StructuredTool(name="plain", description="d", args_schema={"type": "object", "properties": {}}, coroutine=_noop)
    mcp_client.hide_idempotency_key(tool)
    mcp_client.hide_idempotency_key(other)
    assert mcp_client.idempotent == {"save_once"}
    assert tool.args_schema == {
        "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]
    }
    assert "idempotency_key" in schema["properties"]


async def _noop(**kwargs):
    return "ok"


def test_llm_has_a_request_timeout():
    assert autoflow.config.llm.request_timeout == autoflow.config.LLM_TIMEOUT_SECONDS  # type: ignore[attr-defined]


async def test_ledger_failure_after_a_successful_call_propagates(ledger_tools, monkeypatch):
    async def broken_finish(*args, **kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(ledger, "finish", broken_finish)
    with pytest.raises(RuntimeError, match="database down"):
        await run("lookup", {"q": "a"}, "k1", True)
    assert ledger_tools.invocations["lookup"] == 1
