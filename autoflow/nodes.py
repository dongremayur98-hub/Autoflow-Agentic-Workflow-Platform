from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolCall, ToolMessage
from langgraph.graph import END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import default_retry_on, interrupt  # pyright: ignore[reportPrivateImportUsage]  # documented API, just not re-exported

from autoflow import mcp_client
from autoflow.config import llm
from autoflow.prompts import EXECUTOR_PROMPT, FINISH_PROMPT, PLANNER_PROMPT, REVISION_PROMPT
from autoflow.state import Plan, WorkflowState
from autoflow.tools import find_tool, is_read_only

MAX_TOOL_ROUNDS = 6


def tool_list() -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in mcp_client.tools) or "None"


def last_ai_message(state: WorkflowState) -> AIMessage | None:
    return next((m for m in reversed(state.messages) if isinstance(m, AIMessage)), None)


def unanswered_calls(messages: list) -> list[ToolCall]:
    message = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    if message is None:
        return []
    after = messages[messages.index(message) + 1 :]
    answered = {m.tool_call_id for m in after if isinstance(m, ToolMessage)}
    return [c for c in message.tool_calls if (c["id"] or "") not in answered]


def needs_approval(call: ToolCall) -> bool:
    tool = find_tool(call["name"])
    return tool is None or not is_read_only(tool)


def is_transient(exc: Exception) -> bool:
    # LangGraph's default would also retry 400/401, which can never succeed. status_code keeps this provider-agnostic.
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    return default_retry_on(exc)


async def plan_node(state: WorkflowState) -> dict:
    revision = ""
    if state.feedback:
        revision = REVISION_PROMPT.format(plan="\n".join(state.plan), feedback=state.feedback)
    prompt = PLANNER_PROMPT.format(request=state.request, revision=revision, tools=tool_list())
    # json_schema uses the provider's native structured output; the default tool-calling mode can return None.
    plan = await llm.with_structured_output(Plan, method="json_schema").ainvoke(prompt)
    if not isinstance(plan, Plan):
        raise ValueError("The planner returned no plan.")
    return {"plan": plan.steps, "results": [], "decision": "", "feedback": ""}


def approve_plan_node(state: WorkflowState) -> dict:
    # The node re-runs from the top on resume, so nothing with side effects goes before interrupt().
    answer = str(interrupt({"kind": "plan", "request": state.request, "plan": state.plan})).strip()
    if answer.lower() in ("yes", "y"):
        return {"decision": "approve"}
    if answer.lower() in ("no", "n"):
        return {"decision": "reject"}
    return {"decision": "revise", "feedback": answer}


async def execute_node(state: WorkflowState) -> dict:
    new = []
    if not state.messages:
        step = state.plan[len(state.results)]
        previous = "\n".join(state.results) or "None yet."
        new.append(HumanMessage(EXECUTOR_PROMPT.format(request=state.request, step=step, previous=previous)))
    conversation = state.messages + new

    at_cap = state.tool_rounds >= MAX_TOOL_ROUNDS
    if at_cap:
        reply = await llm.ainvoke(conversation + [HumanMessage(FINISH_PROMPT)])
    else:
        model = llm.bind_tools(mcp_client.tools) if mcp_client.tools else llm
        reply = await model.ainvoke(conversation)

    if isinstance(reply, AIMessage) and reply.tool_calls and not at_cap:
        return {"messages": new + [reply], "tool_rounds": state.tool_rounds + 1}
    return {
        "results": state.results + [reply.text],
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "tool_rounds": 0,
    }


def approve_tools_node(state: WorkflowState) -> dict:
    message = last_ai_message(state)
    pending = [c for c in message.tool_calls if needs_approval(c)] if message else []
    calls = [{"name": c["name"], "args": c["args"]} for c in pending]
    answer = str(interrupt({"kind": "tool", "tool_calls": calls})).strip()
    if answer.lower() in ("yes", "y"):
        return {}
    # Small models retry a denied call unless told not to, which would ask the user the same thing twice.
    denied = (
        f"Denied by the user: {answer}. Don't try this action again. "
        "Finish the step without it and say in your result that it wasn't done."
    )
    return {"messages": [ToolMessage(denied, tool_call_id=c["id"] or "", name=c["name"], status="error") for c in pending]}


async def tools_node(state: WorkflowState) -> dict:
    results = []
    for call in unanswered_calls(state.messages):
        call_id = call["id"] or ""
        tool = find_tool(call["name"])
        if tool is None:
            results.append(ToolMessage(f"Unknown tool: {call['name']}", tool_call_id=call_id, status="error"))
            continue
        try:
            results.append(await tool.ainvoke(call))
        except Exception as e:
            # A crashed tool or dropped server is reported to the LLM instead of stopping the workflow.
            results.append(ToolMessage(f"Tool failed: {e}", tool_call_id=call_id, name=call["name"], status="error"))
    return {"messages": results}


def route_after_plan_approval(state: WorkflowState) -> str:
    if state.decision == "revise":
        return "plan"
    if state.decision == "reject":
        return END
    return "execute" if state.plan else END


def route_after_execute(state: WorkflowState) -> str:
    message = state.messages[-1] if state.messages else None
    if isinstance(message, AIMessage) and message.tool_calls:
        return "approve_tools" if any(needs_approval(c) for c in message.tool_calls) else "tools"
    return "execute" if len(state.results) < len(state.plan) else END
