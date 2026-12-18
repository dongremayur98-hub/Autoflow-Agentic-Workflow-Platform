import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult
from langgraph.errors import GraphInterrupt

from autoflow import runlog


def millis(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


class TraceHandler(AsyncCallbackHandler):
    # One per run (config_for builds it), so its retry bookkeeping never outlives the run.
    def __init__(self, workflow_id: str):
        self.workflow_id = workflow_id
        self.nodes: dict[UUID, tuple[str, float]] = {}
        self.llms: dict[UUID, tuple[str, float]] = {}
        self.errors: dict[str, int] = {}

    async def on_chain_start(self, serialized, inputs, *, run_id: UUID, metadata=None, **kwargs: Any) -> None:
        name = kwargs.get("name")
        # LangGraph tags inner runnables with the node's metadata too; only the node's own run has its name.
        if not name or (metadata or {}).get("langgraph_node") != name:
            return
        if self.errors.get(name):
            await runlog.record("retry", name, workflow_id=self.workflow_id, attempt=self.errors[name] + 1)
        self.nodes[run_id] = (name, time.monotonic())

    async def on_chain_end(self, outputs, *, run_id: UUID, **kwargs: Any) -> None:
        if started := self.nodes.pop(run_id, None):
            name, at = started
            # Recovered: a later run of this node (a tool loop) is not a retry.
            self.errors.pop(name, None)
            await runlog.record("node", name, duration_ms=millis(at), workflow_id=self.workflow_id)

    async def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        started = self.nodes.pop(run_id, None)
        if started is None:
            return
        name, at = started
        if isinstance(error, GraphInterrupt):
            self.errors.pop(name, None)
            await runlog.record("node", name, duration_ms=millis(at), workflow_id=self.workflow_id, paused=True)
            return
        self.errors[name] = self.errors.get(name, 0) + 1
        # The class only: a message can carry provider text or secrets.
        await runlog.record(
            "node", name, status="error", duration_ms=millis(at), workflow_id=self.workflow_id,
            error_class=type(error).__name__,
        )

    async def on_chat_model_start(self, serialized, messages, *, run_id: UUID, metadata=None, **kwargs: Any) -> None:
        self.llms[run_id] = (model_name(serialized, metadata, kwargs), time.monotonic())

    async def on_llm_start(self, serialized, prompts, *, run_id: UUID, metadata=None, **kwargs: Any) -> None:
        self.llms[run_id] = (model_name(serialized, metadata, kwargs), time.monotonic())

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        started = self.llms.pop(run_id, None)
        if started is None:
            return
        model, at = started
        detail: dict[str, Any] = {"model": model}
        message = getattr(response.generations[0][0], "message", None) if response.generations and response.generations[0] else None
        usage = getattr(message, "usage_metadata", None)
        if usage:
            detail |= {k: usage[k] for k in ("input_tokens", "output_tokens", "total_tokens") if k in usage}
        await runlog.record("llm", model, duration_ms=millis(at), workflow_id=self.workflow_id, **detail)

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        started = self.llms.pop(run_id, None)
        if started is None:
            return
        model, at = started
        await runlog.record(
            "llm", model, status="error", duration_ms=millis(at), workflow_id=self.workflow_id,
            model=model, error_class=type(error).__name__,
        )


def model_name(serialized, metadata, kwargs) -> str:
    params = kwargs.get("invocation_params") or {}
    found = (metadata or {}).get("ls_model_name") or params.get("model") or params.get("model_name")
    if found:
        return str(found)
    ident = (serialized or {}).get("id") or [(serialized or {}).get("name", "unknown")]
    return str(ident[-1])
