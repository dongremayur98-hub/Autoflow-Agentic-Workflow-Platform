from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

import autoflow.nodes
from autoflow.graph import graph
from autoflow.state import Plan, WorkflowState

STEPS = ["research the market", "write the memo"]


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

    def with_structured_output(self, schema, **kwargs):
        return FakePlanner(self)

    def invoke(self, prompt):
        self.step_prompts.append(str(prompt))
        return AIMessage(content=f"result {len(self.step_prompts)}")


@pytest.fixture
def fake(monkeypatch):
    llm = FakeLLM(list(STEPS))
    monkeypatch.setattr(autoflow.nodes, "llm", llm)
    return llm


def start(request: str):
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    return config, graph.invoke(WorkflowState(request=request), config)


def test_pauses_with_plan(fake):
    _, result = start("do x")
    assert result["__interrupt__"][0].value["plan"] == STEPS
    assert fake.step_prompts == []


def test_approve_runs_every_step_in_order(fake):
    config, _ = start("do x")
    result = graph.invoke(Command(resume=" Yes "), config)
    assert "__interrupt__" not in result
    assert result["results"] == ["result 1", "result 2"]
    assert "research the market" in fake.step_prompts[0]
    assert "write the memo" in fake.step_prompts[1]
    assert "result 1" in fake.step_prompts[1]


def test_reject_ends_without_executing(fake):
    config, _ = start("do x")
    result = graph.invoke(Command(resume="no"), config)
    assert result["decision"] == "reject"
    assert result["results"] == []
    assert fake.step_prompts == []


def test_revise_replans_with_feedback(fake):
    config, _ = start("do x")
    result = graph.invoke(Command(resume="add a review step"), config)
    assert "__interrupt__" in result
    assert len(fake.plan_prompts) == 2
    assert "add a review step" in fake.plan_prompts[1]
    assert "research the market" in fake.plan_prompts[1]
    assert "add a review step" not in fake.plan_prompts[0]


def test_empty_plan_approved_ends(fake):
    fake.steps = []
    config, _ = start("do x")
    result = graph.invoke(Command(resume="y"), config)
    assert result["results"] == []
    assert "__interrupt__" not in result


def test_threads_are_independent(fake):
    c1, _ = start("one")
    c2, _ = start("two")
    graph.invoke(Command(resume="no"), c2)
    result = graph.invoke(Command(resume="yes"), c1)
    assert result["request"] == "one"
    assert len(result["results"]) == 2


def test_missing_plan_raises_clear_error(fake):
    fake.steps = None
    with pytest.raises(ValueError, match="no plan"):
        start("do x")
