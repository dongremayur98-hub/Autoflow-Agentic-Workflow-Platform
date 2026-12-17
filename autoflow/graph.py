from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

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

graph = builder.compile(checkpointer=InMemorySaver())
