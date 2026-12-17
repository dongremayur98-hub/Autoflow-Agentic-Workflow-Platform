import os

os.environ.setdefault("LLM_MODEL", "groq:openai/gpt-oss-20b")
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ["DATABASE_URL"] = "postgresql://localhost:5432/autoflow_test"

import pytest  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import autoflow.nodes  # noqa: E402
from autoflow.db import close_db, init_db  # noqa: E402
from autoflow.graph import graph  # noqa: E402
from autoflow.state import Plan  # noqa: E402


class FakePlanner:
    def __init__(self, llm: "FakeLLM"):
        self.llm = llm

    async def ainvoke(self, prompt):
        self.llm.plan_prompts.append(str(prompt))
        return None if self.llm.steps is None else Plan(steps=self.llm.steps)


class FakeLLM:
    def __init__(self, steps: list[str] | None):
        self.steps = steps
        self.plan_prompts: list[str] = []
        self.step_prompts: list[str] = []
        self.fail_on_step: type[BaseException] | None = None

    def with_structured_output(self, schema, **kwargs):
        return FakePlanner(self)

    async def ainvoke(self, prompt):
        if self.fail_on_step:
            raise self.fail_on_step("LLM unavailable")
        self.step_prompts.append(str(prompt))
        return AIMessage(content=f"result {len(self.step_prompts)}")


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
    await init_db(graph)
    yield
    await close_db()
