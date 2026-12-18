import asyncio
import random
import time
from dataclasses import dataclass
from typing import Literal

import anyio
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.messages.tool import ToolCall
from mcp.shared.exceptions import McpError

from autoflow import ledger, mcp_client, observability, runlog
from autoflow.config import TOOL_TIMEOUT_SECONDS
from autoflow.models import ToolExecution
from autoflow.policy import shape_output
from autoflow.tools import policy_of
from autoflow.workflows import Fence

TOOL_MAX_ATTEMPTS = 3
BACKOFF_BASE = 0.5
# A module attribute, so a test can replace the sleep without patching asyncio for the whole process.
sleep = asyncio.sleep


# Verified: a server-side tool error comes back as a ToolMessage(status="error"), not an exception;
# mcp reports a closed connection as McpError -32000 and its own request timeout as McpError 408.
def classify(exc: BaseException) -> Literal["transient", "permanent"]:
    exc = mcp_client.first_error(exc)
    if isinstance(exc, (TimeoutError, ConnectionError, OSError, anyio.ClosedResourceError, anyio.BrokenResourceError)):
        return "transient"
    if isinstance(exc, McpError) and exc.error.code in (408, -32000):
        return "transient"
    return "permanent"


def millis(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


@dataclass
class CallResult:
    status: str
    message: ToolMessage


def text_of(content: str | list) -> str:
    if isinstance(content, str):
        return content
    return " ".join(b["text"] if isinstance(b, dict) and "text" in b else str(b) for b in content)


def error_message(call: ToolCall, text: str) -> ToolMessage:
    # Exception text can carry a URL with a password or a key; it goes to the model, the checkpoint and the ledger.
    return ToolMessage(
        content=f"Tool failed: {observability.redact(text)}", tool_call_id=call["id"] or "", name=call["name"], status="error"
    )


async def run_attempts(tool: BaseTool, call: ToolCall, safe: bool) -> tuple[str, ToolMessage, dict | None]:
    attempts = TOOL_MAX_ATTEMPTS if safe else 1
    policy = policy_of(tool)
    timeout = (policy.timeout_s if policy else None) or TOOL_TIMEOUT_SECONDS
    for attempt in range(attempts):
        started = time.monotonic()
        try:
            async with asyncio.timeout(timeout):
                reply = await tool.ainvoke(call)
        except Exception as e:
            kind = classify(e)
            # Never args or results: a tool's content is not ours to copy into a trace.
            await runlog.record(
                "tool", tool.name, status="error", duration_ms=millis(started), attempt=attempt + 1, safe=safe, classification=kind
            )
            reason = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            if isinstance(e, TimeoutError):
                reason = f"timed out after {timeout:g} seconds"
            if kind == "permanent":
                return ledger.FAILED_PERMANENT, error_message(call, reason), None
            if attempt + 1 < attempts:
                delay = BACKOFF_BASE * 2**attempt * (1 + random.random() / 2)
                await runlog.record("retry", tool.name, attempt=attempt + 2, delay_s=round(delay, 3))
                await sleep(delay)
                continue
            # A write may have happened before the failure, so we can't call it failed.
            unknown = f"{reason}. The result is unknown: the action may or may not have been done."
            if not safe:
                return ledger.OUTCOME_UNKNOWN, error_message(call, unknown), None
            return ledger.FAILED_TRANSIENT, error_message(call, unknown if tool.name in mcp_client.idempotent else reason), None
        if reply.status == "error":
            await runlog.record(
                "tool", tool.name, status="error", duration_ms=millis(started), attempt=attempt + 1, safe=safe, classification="permanent"
            )
            return ledger.FAILED_PERMANENT, error_message(call, text_of(reply.content)), None
        # Recorded by the caller after the ledger row is final: a slow insert here would widen
        # the window in which a crash leaves a done write "started".
        return ledger.SUCCEEDED, reply, {"duration_ms": millis(started), "attempt": attempt + 1, "safe": safe}
    raise ValueError("TOOL_MAX_ATTEMPTS must be at least 1")


async def execute_call(tool: BaseTool, call: ToolCall, key: str, safe: bool, fence: Fence | None = None) -> CallResult:
    if tool.name in mcp_client.idempotent:
        call = {**call, "args": {**call["args"], "idempotency_key": key}}
    status, message, success_event = await run_attempts(tool, call, safe)
    policy = policy_of(tool)
    # Outside the try/except above: a ledger failure after a successful call must propagate, not become a tool error.
    if status == ledger.SUCCEEDED:
        message = message.model_copy(update={"content": shape_output(tool.name, message.content, policy)})
        await ledger.finish(key, status, result=message.content, fence=fence)
        if success_event:
            await runlog.record("tool", tool.name, **success_event)
    else:
        # Error text can carry server-supplied content (fetch puts a whole robots.txt in it), so it is shaped too.
        error = str(shape_output(tool.name, text_of(message.content).removeprefix("Tool failed: "), policy))
        message = error_message(call, error)
        await ledger.finish(key, status, error=error, fence=fence)
    return CallResult(status, message)


def stored_message(row: ToolExecution, call: ToolCall) -> ToolMessage:
    call_id = call["id"] or ""
    if row.status == ledger.SUCCEEDED:
        return ToolMessage(content=row.result, tool_call_id=call_id, name=call["name"])  # type: ignore[arg-type]
    if row.status == ledger.FAILED_PERMANENT:
        return error_message(call, row.error or "unknown error")
    if row.status == ledger.SKIPPED:
        return ToolMessage(
            content="Skipped by the reviewer; this action was not done.",
            tool_call_id=call_id, name=call["name"], status="error",
        )
    raise ValueError(f"no stored message for status {row.status}")
