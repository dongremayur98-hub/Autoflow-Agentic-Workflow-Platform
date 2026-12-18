import asyncio
import functools
import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("LLM_MODEL", "groq:openai/gpt-oss-20b")
os.environ.setdefault("GROQ_API_KEY", "test-key")
# The override exists for CI, where the notes server subprocess gets only the URL (not PGUSER) and needs the user in it.
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "postgresql://localhost:5432/autoflow_test")

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from tests.helpers import alembic_config  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402
from sqlalchemy import text  # noqa: E402

import autoflow.mcp_client  # noqa: E402
import autoflow.nodes  # noqa: E402
from autoflow import ledger  # noqa: E402
from autoflow.db import close_db, engine, init_db  # noqa: E402
from autoflow.graph import build_graph  # noqa: E402
from autoflow.state import Plan  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


class Crash(BaseException):
    """Stands in for a process dying mid-tool: `execute_call` only catches Exception."""


class FakePlanner:
    def __init__(self, llm: "FakeLLM"):
        self.llm = llm

    async def ainvoke(self, prompt):
        self.llm.fail_next()
        self.llm.plan_prompts.append(str(prompt))
        return None if self.llm.steps is None else Plan(steps=self.llm.steps)


class FakeLLM:
    def __init__(self, steps: list[str] | None):
        self.steps = steps
        self.plan_prompts: list[str] = []
        self.step_prompts: list[str] = []
        self.fail_on_step: type[BaseException] | None = None
        self.replies: list[AIMessage] = []
        self.bound: list[str] = []
        self.bound_calls = 0
        self.messages_seen: list[list] = []
        self.failures: list[BaseException | None] = []  # None = let that call succeed
        self.attempts = 0

    def fail_next(self):
        self.attempts += 1
        error = self.failures.pop(0) if self.failures else None
        if error is not None:
            raise error

    def with_structured_output(self, schema, **kwargs):
        return FakePlanner(self)

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return FakeBound(self)

    async def ainvoke(self, prompt):
        self.fail_next()
        if self.fail_on_step:
            raise self.fail_on_step("LLM unavailable")
        self.step_prompts.append(str(prompt))
        self.messages_seen.append(list(prompt) if isinstance(prompt, list) else [prompt])
        if self.replies:
            return self.replies.pop(0)
        return AIMessage(content=f"result {len(self.step_prompts)}")


class FakeBound:
    def __init__(self, llm: FakeLLM):
        self.llm = llm

    async def ainvoke(self, prompt):
        self.llm.bound_calls += 1
        return await self.llm.ainvoke(prompt)


@pytest.fixture
def fake(monkeypatch):
    llm = FakeLLM(["research the market", "write the memo"])
    monkeypatch.setattr(autoflow.nodes, "get_llm", lambda: llm)
    return llm


# One event loop for the whole session: the async pool is bound to the loop that opened it.
@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


# A psycopg pool can't be reopened once closed, so this is the only place that closes it.
def with_workflow_row(function):
    # Tests drive graphs under bare thread ids; the foreign key needs a workflows row before the first ledger or approval row.
    @functools.wraps(function)
    async def wrapper(*args, **kwargs):
        workflow_id = inspect.signature(function).bind(*args, **kwargs).arguments["workflow_id"]
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO workflows (id, request, status) VALUES (:id, 'test', 'stopped') ON CONFLICT DO NOTHING"),
                {"id": workflow_id},
            )
        return await function(*args, **kwargs)

    return wrapper


@pytest.fixture(scope="session")
async def database(anyio_backend):
    await asyncio.to_thread(command.upgrade, alembic_config(ROOT / "alembic.ini"), "head")
    from autoflow import approvals

    ledger_begin, approvals_request = ledger.begin, approvals.request
    ledger.begin, approvals.request = with_workflow_row(ledger_begin), with_workflow_row(approvals_request)
    yield await init_db()
    ledger.begin, approvals.request = ledger_begin, approvals_request
    await close_db()


@pytest.fixture(scope="session")
def app_graph(database):
    import tests.helpers

    built = build_graph(database)
    tests.helpers.app_graph = built
    return built


async def empty_ledger():
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE tool_executions, audit_events, approvals, run_events"))


@pytest.fixture
async def actor_keys(database) -> dict[str, str]:
    from autoflow import auth

    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE actors, workflows CASCADE"))
    keys = {}
    for label, role in [("requester", "requester"), ("other_requester", "requester"), ("approver", "approver"), ("admin", "admin")]:
        _, keys[label] = await auth.create_actor(label, role)
    return keys


# Async and on `database`: tools_node records every call in the tool_executions table.
@pytest.fixture
async def fake_tools(monkeypatch, database):
    await empty_ledger()
    calls: list[tuple[str, dict]] = []

    def lookup(q: str) -> str:
        """Look something up."""
        calls.append(("lookup", {"q": q}))
        return f"found {q}"

    def save(text: str) -> str:
        """Save text."""
        calls.append(("save", {"text": text}))
        return "saved"

    def boom() -> str:
        """Always fails."""
        raise RuntimeError("connection lost")

    # Same metadata shape the MCP adapter produces for real tools.
    tools = [
        StructuredTool.from_function(lookup, metadata={"readOnlyHint": True}),
        StructuredTool.from_function(save),
        StructuredTool.from_function(boom, metadata={"readOnlyHint": True}),
    ]
    monkeypatch.setattr(autoflow.mcp_client, "tools", tools)
    return calls


@pytest.fixture
def crash_once(fake_tools):
    # A read-only tool that kills the run the first time it is called; put it after a write call in a batch.
    state = {"crashed": False}

    def crash() -> str:
        """Dies once."""
        if not state["crashed"]:
            state["crashed"] = True
            raise Crash()
        return "ok"

    autoflow.mcp_client.tools.append(StructuredTool.from_function(crash, metadata={"readOnlyHint": True}))
    return Crash


@dataclass
class LedgerTools:
    calls: list[tuple[str, dict]] = field(default_factory=list)
    invocations: dict[str, int] = field(default_factory=dict)
    keys_received: list[str | None] = field(default_factory=list)
    fail_first: int = 0
    slow_first: bool = False


@pytest.fixture
async def ledger_tools(monkeypatch, database):
    await empty_ledger()
    env = LedgerTools()
    seen: set[str] = set()

    def count(name: str) -> int:
        env.invocations[name] = env.invocations.get(name, 0) + 1
        return env.invocations[name]

    def lookup(q: str) -> str:
        """Look something up."""
        count("lookup")
        return f"found {q}"

    def save(text: str) -> str:
        """Save text."""
        count("save")
        env.calls.append(("save", {"text": text}))
        return "saved"

    # Slow and flaky tools are async so a timeout can cancel them; a sync tool runs in a thread that can't be stopped.
    async def slow_save(text: str) -> str:
        """Save text, slowly."""
        count("slow_save")
        env.calls.append(("slow_save", {"text": text}))
        await asyncio.sleep(5)
        return "saved"

    async def flaky_lookup(q: str) -> str:
        """Look something up; fails the first `fail_first` times."""
        if count("flaky_lookup") <= env.fail_first:
            raise ConnectionError("connection reset")
        return f"found {q}"

    async def save_once(text: str, idempotency_key: str) -> str:
        """Save text; a repeated idempotency key is not saved again."""
        count("save_once")
        env.keys_received.append(idempotency_key)
        if idempotency_key not in seen:
            seen.add(idempotency_key)
            env.calls.append(("save_once", {"text": text}))
            if env.slow_first:
                env.slow_first = False
                await asyncio.sleep(5)
        return "saved"

    def rich() -> list[dict]:
        """Returns content blocks."""
        count("rich")
        return [{"type": "text", "text": "block one"}, {"type": "text", "text": "block two"}]

    read_only = {"readOnlyHint": True}
    tools = [
        StructuredTool.from_function(lookup, metadata=read_only),
        StructuredTool.from_function(save),
        StructuredTool.from_function(coroutine=slow_save, name="slow_save", description="Save text, slowly."),
        StructuredTool.from_function(coroutine=flaky_lookup, name="flaky_lookup", description="Flaky lookup.", metadata=read_only),
        StructuredTool.from_function(coroutine=save_once, name="save_once", description="Idempotent save."),
        StructuredTool.from_function(rich, metadata=read_only),
    ]
    monkeypatch.setattr(autoflow.mcp_client, "tools", tools)
    monkeypatch.setattr(autoflow.mcp_client, "idempotent", {"save_once"})
    return env


@pytest.fixture
def finish_fails_once(monkeypatch):
    # The tool ran, then recording its success failed: the row is left `started`, as after a crash at that moment.
    real_finish = ledger.finish
    state = {"failed": False}

    async def finish(key, status, result=None, error=None, fence=None):
        if status == ledger.SUCCEEDED and not state["failed"]:
            state["failed"] = True
            raise RuntimeError("database down")
        await real_finish(key, status, result=result, error=error, fence=fence)

    monkeypatch.setattr(ledger, "finish", finish)


@pytest.fixture
async def worker(monkeypatch, app_graph):
    import autoflow.config
    from autoflow import worker as worker_module

    monkeypatch.setattr(autoflow.config, "WORKER_POLL_SECONDS", 0.05)
    stop = asyncio.Event()
    task = asyncio.create_task(worker_module.run_forever(app_graph, "test-worker", stop))
    yield
    stop.set()
    await task
