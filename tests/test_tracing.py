from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.graph import END, START, StateGraph
from sqlalchemy import text
from typing_extensions import TypedDict

from autoflow import runlog, service, tracing, workflows
from autoflow.db import engine
from autoflow.tracing import TraceHandler

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def empty_events(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE run_events, workflows CASCADE"))


@pytest.fixture
def wid() -> str:
    # Checkpoints outlive a test run, so a fixed id would resume the previous run instead of starting one.
    return f"w-{uuid4().hex[:8]}"


async def run_to_pause(app_graph, workflow_id: str) -> str | None:
    await workflows.create(workflow_id, "do x")
    return await service.run_now(app_graph, workflow_id, "t", allowed_from=(workflows.QUEUED,))


async def test_callbacks_reach_an_llm_call_inside_a_graph_node():
    class S(TypedDict):
        out: str

    model = GenericFakeChatModel(
        messages=iter(
            [AIMessage(content="hi", usage_metadata={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7})]
        )
    )

    async def node(state: S) -> dict:
        return {"out": (await model.ainvoke("hello")).text}

    graph = StateGraph(S).add_node("ask", node).add_edge(START, "ask").add_edge("ask", END).compile()
    await graph.ainvoke({"out": ""}, {"callbacks": [TraceHandler("w1")]})
    events = await runlog.events("w1")
    llm = [e for e in events if e.kind == "llm"]
    assert len(llm) == 1
    assert (llm[0].detail["input_tokens"], llm[0].detail["output_tokens"], llm[0].detail["total_tokens"]) == (3, 4, 7)
    assert llm[0].duration_ms is not None
    assert [e.name for e in events if e.kind == "node"] == ["ask"]


async def test_node_events_for_a_full_run_in_order(fake, fake_tools, app_graph, wid):
    assert await run_to_pause(app_graph, wid) == workflows.AWAITING
    events = await runlog.events(wid)
    assert [e.name for e in events if e.kind == "node"][:2] == ["plan", "approve_plan"]
    assert all(e.workflow_id == wid and e.run_attempt == 1 for e in events)
    assert all(e.duration_ms is not None for e in events if e.kind == "node")


async def test_a_pause_for_approval_is_not_recorded_as_an_error(fake, fake_tools, app_graph, wid):
    await run_to_pause(app_graph, wid)
    paused = [e for e in await runlog.events(wid) if e.name == "approve_plan"]
    assert [e.status for e in paused] == ["ok"]
    assert paused[0].detail.get("paused") is True


async def test_a_failing_node_that_is_retried_shows_error_then_retry_then_ok(fake, fake_tools, app_graph, wid):
    fake.failures = [ConnectionError("boom"), None]
    await run_to_pause(app_graph, wid)
    plan = [e for e in await runlog.events(wid) if e.name == "plan" and e.kind in ("node", "retry")]
    assert [(e.kind, e.status) for e in plan] == [("node", "error"), ("retry", "ok"), ("node", "ok")]
    assert plan[0].detail["error_class"] == "ConnectionError"
    assert plan[1].detail["attempt"] == 2


async def test_llm_event_without_usage_metadata_omits_tokens(database):
    handler = TraceHandler("w1")
    run_id = uuid4()
    await handler.on_chat_model_start({"name": "m"}, [[]], run_id=run_id, metadata={"ls_model_name": "m"})
    result = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="x"))]])
    await handler.on_llm_end(result, run_id=run_id)
    (event,) = await runlog.events("w1")
    assert event.kind == "llm" and event.name == "m"
    assert "input_tokens" not in event.detail


async def test_a_handler_bug_does_not_fail_the_run(fake, fake_tools, app_graph, wid, monkeypatch):
    def broken(started):
        raise RuntimeError("trace bug")

    monkeypatch.setattr(tracing, "millis", broken)
    assert await run_to_pause(app_graph, wid) == workflows.AWAITING


async def test_a_failing_event_insert_does_not_fail_the_run(fake, fake_tools, app_graph, wid, monkeypatch):
    def broken():
        raise RuntimeError("trace db down")

    monkeypatch.setattr(runlog, "session", broken)
    assert await run_to_pause(app_graph, wid) == workflows.AWAITING


async def test_error_event_holds_the_class_not_the_message(fake, fake_tools, app_graph, wid):
    fake.failures = [RuntimeError("secret-xyz")]
    await run_to_pause(app_graph, wid)
    events = await runlog.events(wid)
    assert any(e.status == "error" and e.detail["error_class"] == "RuntimeError" for e in events)
    assert "secret-xyz" not in str([e.detail for e in events])




async def test_a_node_that_recovered_once_does_not_report_a_retry_on_every_later_run():
    class S(TypedDict):
        n: int

    calls = {"count": 0}

    async def work(state: S) -> dict:
        calls["count"] += 1
        if calls["count"] == 1:
            raise ConnectionError("blip")
        return {"n": state["n"] + 1}

    def again(state: S) -> str:
        return "work" if state["n"] < 3 else END

    from langgraph.types import RetryPolicy

    graph = (
        StateGraph(S)
        .add_node("work", work, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.01, retry_on=ConnectionError))
        .add_edge(START, "work")
        .add_conditional_edges("work", again, ["work", END])
        .compile()
    )
    wid = f"w-{uuid4().hex[:8]}"
    await graph.ainvoke({"n": 0}, {"callbacks": [TraceHandler(wid)]})
    kinds = [(e.kind, e.status) for e in await runlog.events(wid)]
    assert kinds.count(("retry", "ok")) == 1
    assert kinds == [("node", "error"), ("retry", "ok")] + [("node", "ok")] * 3
