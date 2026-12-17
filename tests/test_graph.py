from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from autoflow.graph import builder, workflow_status
from autoflow.state import WorkflowState

pytestmark = pytest.mark.anyio


@pytest.fixture
def graph():
    return builder.compile(checkpointer=InMemorySaver())


async def start(graph, request: str):
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    return config, await graph.ainvoke(WorkflowState(request=request), config)


async def test_pauses_with_plan(fake, graph):
    _, result = await start(graph, "do x")
    assert result["__interrupt__"][0].value["plan"] == ["research the market", "write the memo"]
    assert fake.step_prompts == []


async def test_approve_runs_every_step_in_order(fake, graph):
    config, _ = await start(graph, "do x")
    result = await graph.ainvoke(Command(resume=" Yes "), config)
    assert "__interrupt__" not in result
    assert result["results"] == ["result 1", "result 2"]
    assert "research the market" in fake.step_prompts[0]
    assert "write the memo" in fake.step_prompts[1]
    assert "result 1" in fake.step_prompts[1]


async def test_reject_ends_without_executing(fake, graph):
    config, _ = await start(graph, "do x")
    result = await graph.ainvoke(Command(resume="no"), config)
    assert result["decision"] == "reject"
    assert result["results"] == []
    assert fake.step_prompts == []


async def test_revise_replans_with_feedback(fake, graph):
    config, _ = await start(graph, "do x")
    result = await graph.ainvoke(Command(resume="add a review step"), config)
    assert "__interrupt__" in result
    assert len(fake.plan_prompts) == 2
    assert "add a review step" in fake.plan_prompts[1]
    assert "research the market" in fake.plan_prompts[1]
    assert "add a review step" not in fake.plan_prompts[0]


async def test_empty_plan_approved_ends(fake, graph):
    fake.steps = []
    config, _ = await start(graph, "do x")
    result = await graph.ainvoke(Command(resume="y"), config)
    assert result["results"] == []
    assert "__interrupt__" not in result


async def test_threads_are_independent(fake, graph):
    c1, _ = await start(graph, "one")
    c2, _ = await start(graph, "two")
    await graph.ainvoke(Command(resume="no"), c2)
    result = await graph.ainvoke(Command(resume="yes"), c1)
    assert result["request"] == "one"
    assert len(result["results"]) == 2


async def test_missing_plan_raises_clear_error(fake, graph):
    fake.steps = None
    with pytest.raises(ValueError, match="no plan"):
        await start(graph, "do x")


async def test_status_awaiting_then_completed(fake, graph):
    config, _ = await start(graph, "do x")
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"
    await graph.ainvoke(Command(resume="yes"), config)
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_status_rejected(fake, graph):
    config, _ = await start(graph, "do x")
    await graph.ainvoke(Command(resume="no"), config)
    assert workflow_status(await graph.aget_state(config)) == "rejected"


async def test_status_not_found(graph):
    config: RunnableConfig = {"configurable": {"thread_id": "nope"}}
    assert workflow_status(await graph.aget_state(config)) == "not found"


async def test_status_stopped_when_step_fails(fake, graph):
    fake.fail_on_step = RuntimeError
    config, _ = await start(graph, "do x")
    with pytest.raises(RuntimeError):
        await graph.ainvoke(Command(resume="yes"), config)
    assert workflow_status(await graph.aget_state(config)) == "stopped"
