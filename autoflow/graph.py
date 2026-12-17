from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import StateSnapshot

from autoflow.nodes import approve_node, execute_node, plan_node, route_after_approval, route_after_execute
from autoflow.state import WorkflowState

builder = StateGraph(WorkflowState)

builder.add_node("plan", plan_node)
builder.add_node("approve", approve_node)
builder.add_node("execute", execute_node)

builder.add_edge(START, "plan")
builder.add_edge("plan", "approve")
builder.add_conditional_edges("approve", route_after_approval, ["plan", "execute", END])
builder.add_conditional_edges("execute", route_after_execute, ["execute", END])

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
