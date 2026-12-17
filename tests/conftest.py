import os

os.environ.setdefault("LLM_MODEL", "groq:openai/gpt-oss-20b")
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ["DATABASE_URL"] = "postgresql://localhost:5432/autoflow_test"

import pytest  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import autoflow.nodes  # noqa: E402
from autoflow.db import init_db, pool  # noqa: E402
from autoflow.state import Plan  # noqa: E402


class FakePlanner:
    def __init__(self, llm: "FakeLLM"):
        self.llm = llm

    def invoke(self, prompt):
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

    def invoke(self, prompt):
        if self.fail_on_step:
            raise self.fail_on_step("LLM unavailable")
        self.step_prompts.append(str(prompt))
        return AIMessage(content=f"result {len(self.step_prompts)}")


@pytest.fixture
def fake(monkeypatch):
    llm = FakeLLM(["research the market", "write the memo"])
    monkeypatch.setattr(autoflow.nodes, "llm", llm)
    return llm


# A psycopg pool can't be reopened once closed, so this is the only place that closes it.
@pytest.fixture(scope="session")
def database():
    init_db()
    yield
    pool.close()
