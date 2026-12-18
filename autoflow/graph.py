from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, RetryPolicy, StateSnapshot

from autoflow.nodes import (
    approve_plan_node,
    approve_tools_node,
    execute_node,
    is_transient,
    plan_node,
    reconcile_node,
    route_after_execute,
    route_after_plan,
    route_after_plan_approval,
    route_after_tools,
    tools_node,
)
from autoflow.state import WorkflowState
from autoflow.tracing import TraceHandler
from autoflow.workflows import Fence

llm_retry = RetryPolicy(max_attempts=3, initial_interval=1.0, retry_on=is_transient)

builder = StateGraph(WorkflowState)

builder.add_node("plan", plan_node, retry_policy=llm_retry)
builder.add_node("approve_plan", approve_plan_node)
builder.add_node("execute", execute_node, retry_policy=llm_retry)
builder.add_node("approve_tools", approve_tools_node)
builder.add_node("tools", tools_node)
builder.add_node("reconcile", reconcile_node)

builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", route_after_plan, ["approve_plan", END])
builder.add_conditional_edges("approve_plan", route_after_plan_approval, ["plan", "execute", END])
builder.add_conditional_edges("execute", route_after_execute, ["approve_tools", "tools", "execute", END])
builder.add_edge("approve_tools", "tools")
builder.add_conditional_edges("tools", route_after_tools, ["execute", "reconcile", END])
builder.add_edge("reconcile", "tools")

def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    return builder.compile(checkpointer=checkpointer)


def config_for(workflow_id: str, fence: Fence | None = None) -> RunnableConfig:
    # Tool loops add two graph steps per round; the default limit of 25 would cut long runs short.
    return {
        "configurable": {"thread_id": workflow_id, "fence": fence},
        "recursion_limit": 100,
        "callbacks": [TraceHandler(workflow_id)],
    }


async def run_graph(graph: CompiledStateGraph, payload: WorkflowState | Command | None, config: RunnableConfig) -> dict:
    # The default "async" durability writes the checkpoint in the background, so a crash can lose the last step.
    return await graph.ainvoke(payload, config, durability="sync")


def workflow_status(snapshot: StateSnapshot) -> str:
    if not snapshot.values:
        return "not found"
    if snapshot.interrupts:
        return "needs reconciliation" if snapshot.interrupts[0].value.get("kind") == "reconcile" else "awaiting approval"
    if snapshot.next:
        return "stopped"
    if snapshot.values.get("outcome") == "failed":
        return "failed"
    if snapshot.values.get("decision") == "reject":
        return "rejected"
    plan, results = snapshot.values.get("plan", []), snapshot.values.get("results", [])
    # A finished graph with fewer results than steps is a bug or a lost step, not a success.
    return "completed" if plan and len(results) == len(plan) else "failed"

