from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from autoflow.graph import builder, workflow_status
from autoflow.state import WorkflowState


@pytest.fixture
def graph():
    return builder.compile(checkpointer=InMemorySaver())


def start(graph, request: str):
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    return config, graph.invoke(WorkflowState(request=request), config)


def test_pauses_with_plan(fake, graph):
    _, result = start(graph, "do x")
    assert result["__interrupt__"][0].value["plan"] == ["research the market", "write the memo"]
    assert fake.step_prompts == []


def test_approve_runs_every_step_in_order(fake, graph):
    config, _ = start(graph, "do x")
    result = graph.invoke(Command(resume=" Yes "), config)
    assert "__interrupt__" not in result
    assert result["results"] == ["result 1", "result 2"]
    assert "research the market" in fake.step_prompts[0]
    assert "write the memo" in fake.step_prompts[1]
    assert "result 1" in fake.step_prompts[1]


def test_reject_ends_without_executing(fake, graph):
    config, _ = start(graph, "do x")
    result = graph.invoke(Command(resume="no"), config)
    assert result["decision"] == "reject"
    assert result["results"] == []
    assert fake.step_prompts == []


def test_revise_replans_with_feedback(fake, graph):
    config, _ = start(graph, "do x")
    result = graph.invoke(Command(resume="add a review step"), config)
    assert "__interrupt__" in result
    assert len(fake.plan_prompts) == 2
    assert "add a review step" in fake.plan_prompts[1]
    assert "research the market" in fake.plan_prompts[1]
    assert "add a review step" not in fake.plan_prompts[0]


def test_empty_plan_approved_ends(fake, graph):
    fake.steps = []
    config, _ = start(graph, "do x")
    result = graph.invoke(Command(resume="y"), config)
    assert result["results"] == []
    assert "__interrupt__" not in result


def test_threads_are_independent(fake, graph):
    c1, _ = start(graph, "one")
    c2, _ = start(graph, "two")
    graph.invoke(Command(resume="no"), c2)
    result = graph.invoke(Command(resume="yes"), c1)
    assert result["request"] == "one"
    assert len(result["results"]) == 2


def test_missing_plan_raises_clear_error(fake, graph):
    fake.steps = None
    with pytest.raises(ValueError, match="no plan"):
        start(graph, "do x")


def test_status_awaiting_then_completed(fake, graph):
    config, _ = start(graph, "do x")
    assert workflow_status(graph.get_state(config)) == "awaiting approval"
    graph.invoke(Command(resume="yes"), config)
    assert workflow_status(graph.get_state(config)) == "completed"


def test_status_rejected(fake, graph):
    config, _ = start(graph, "do x")
    graph.invoke(Command(resume="no"), config)
    assert workflow_status(graph.get_state(config)) == "rejected"


def test_status_not_found(graph):
    config: RunnableConfig = {"configurable": {"thread_id": "nope"}}
    assert workflow_status(graph.get_state(config)) == "not found"


def test_status_stopped_when_step_fails(fake, graph):
    fake.fail_on_step = RuntimeError
    config, _ = start(graph, "do x")
    with pytest.raises(RuntimeError):
        graph.invoke(Command(resume="yes"), config)
    assert workflow_status(graph.get_state(config)) == "stopped"
