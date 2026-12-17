import asyncio
import os
from pathlib import Path

os.environ.setdefault("LLM_MODEL", "groq:openai/gpt-oss-20b")
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ["DATABASE_URL"] = "postgresql://localhost:5432/autoflow_test"

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402

import autoflow.mcp_client  # noqa: E402
import autoflow.nodes  # noqa: E402
from autoflow.db import close_db, init_db  # noqa: E402
from autoflow.graph import graph  # noqa: E402
from autoflow.state import Plan  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


class Crash(BaseException):
    """Stands in for a process dying mid-tool: `tools_node` only catches Exception."""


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
    monkeypatch.setattr(autoflow.nodes, "llm", llm)
    return llm


# One event loop for the whole session: the async pool is bound to the loop that opened it.
@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


# A psycopg pool can't be reopened once closed, so this is the only place that closes it.
@pytest.fixture(scope="session")
async def database(anyio_backend):
    await asyncio.to_thread(command.upgrade, Config(ROOT / "alembic.ini"), "head")
    await init_db(graph)
    yield
    await close_db()


@pytest.fixture
def fake_tools(monkeypatch):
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
