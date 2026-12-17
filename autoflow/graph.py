from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy, StateSnapshot

from autoflow.nodes import (
    approve_plan_node,
    approve_tools_node,
    execute_node,
    is_transient,
    needs_approval,
    plan_node,
    route_after_execute,
    route_after_plan_approval,
    tools_node,
    unanswered_calls,
)
from autoflow.state import WorkflowState

llm_retry = RetryPolicy(max_attempts=3, initial_interval=1.0, retry_on=is_transient)

builder = StateGraph(WorkflowState)

builder.add_node("plan", plan_node, retry_policy=llm_retry)
builder.add_node("approve_plan", approve_plan_node)
builder.add_node("execute", execute_node, retry_policy=llm_retry)
builder.add_node("approve_tools", approve_tools_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "plan")
builder.add_edge("plan", "approve_plan")
builder.add_conditional_edges("approve_plan", route_after_plan_approval, ["plan", "execute", END])
builder.add_conditional_edges("execute", route_after_execute, ["approve_tools", "tools", "execute", END])
builder.add_edge("approve_tools", "tools")
builder.add_edge("tools", "execute")

graph = builder.compile()


def config_for(workflow_id: str) -> RunnableConfig:
    # Tool loops add two graph steps per round; the default limit of 25 would cut long runs short.
    return {"configurable": {"thread_id": workflow_id}, "recursion_limit": 100}


def workflow_status(snapshot: StateSnapshot) -> str:
    if not snapshot.values:
        return "not found"
    if snapshot.interrupts:
        return "awaiting approval"
    if snapshot.next:
        return "stopped"
    if snapshot.values.get("decision") == "reject":
        return "rejected"
    return "completed"


async def prepare_resume(graph: CompiledStateGraph, config: RunnableConfig) -> None:
    snapshot = await graph.aget_state(config)
    # A write that ran before a crash isn't checkpointed; re-running `tools` could repeat it unasked. Rewinding to just
    # after `execute` sends it through approve_tools again. (Command(goto=...) would run the pending tools node too.)
    if snapshot.next == ("tools",) and any(needs_approval(c) for c in unanswered_calls(snapshot.values["messages"])):
        await graph.aupdate_state(config, {}, as_node="execute")
