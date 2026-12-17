from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import default_retry_on, interrupt  # pyright: ignore[reportPrivateImportUsage]  # documented API, just not re-exported

from autoflow import ledger, mcp_client
from autoflow.config import llm
from autoflow.execution import execute_call, stored_message
from autoflow.prompts import EXECUTOR_PROMPT, FINISH_PROMPT, PLANNER_PROMPT, REVISION_PROMPT
from autoflow.state import Plan, WorkflowState
from autoflow.tools import find_tool, is_read_only, is_safe_to_repeat

MAX_TOOL_ROUNDS = 6


def tool_list() -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in mcp_client.tools) or "None"


def last_ai_message(state: WorkflowState) -> AIMessage | None:
    return next((m for m in reversed(state.messages) if isinstance(m, AIMessage)), None)


def thread_id(config: RunnableConfig) -> str:
    return config.get("configurable", {})["thread_id"]


def unanswered_calls(state: WorkflowState, message: AIMessage) -> list[tuple[int, ToolCall]]:
    after = state.messages[state.messages.index(message) + 1 :]
    answered = {m.tool_call_id for m in after if isinstance(m, ToolMessage)}
    # The position in the message, not the provider's call id (which can be empty), identifies a call in the ledger.
    return [(i, c) for i, c in enumerate(message.tool_calls) if (c["id"] or "") not in answered]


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
        # Answers are matched to calls by id; an empty id would make every empty-id call look answered at once.
        for call in reply.tool_calls:
            call["id"] = call["id"] or f"call_{uuid4().hex}"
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


async def tools_node(state: WorkflowState, config: RunnableConfig) -> dict:
    message = last_ai_message(state)
    if message is None:
        return {}
    workflow_id = thread_id(config)
    done = []
    for index, call in unanswered_calls(state, message):
        tool = find_tool(call["name"])
        if tool is None:
            done.append(ToolMessage(f"Unknown tool: {call['name']}", tool_call_id=call["id"] or "", status="error"))
            continue
        key = ledger.idempotency_key(workflow_id, message.id or "", index)
        row, created = await ledger.begin(
            key, workflow_id, len(state.results), call["name"], call["args"], write=not is_read_only(tool)
        )
        safe = is_safe_to_repeat(tool)
        action = ledger.next_action(row, created, safe)
        if action == "reuse":
            done.append(stored_message(row, call))
            continue
        if action == "reconcile":
            error = row.error or "The run stopped before the result was recorded."
            await ledger.finish(key, ledger.OUTCOME_UNKNOWN, error=error)
        else:
            if not created:
                await ledger.restart(key)
            result = await execute_call(tool, call, key, safe)
            if result.status != ledger.OUTCOME_UNKNOWN:
                done.append(result.message)
                continue
        # Calls after this one wait: the human's answer may change what the LLM should do next.
        return {"messages": done, "outcome": "needs_reconciliation", "error": f"{call['name']} may or may not have run"}
    return {"messages": done}


def reconcile_answer(answer: str) -> tuple[str, str] | None:
    word, _, text = answer.strip().partition(" ")
    decision, text = word.lower(), text.strip()
    if decision in ("retry", "skip") or (decision == "done" and text):
        return decision, text
    return None


async def reconcile_node(state: WorkflowState, config: RunnableConfig) -> dict:
    rows = await ledger.unknown_for(thread_id(config))
    if not rows:
        return {"outcome": "", "error": ""}
    calls = [{"tool": r.tool_name, "args": r.args} for r in rows]
    # Each interrupt() gets the next answer when the node re-runs, so a bad answer just asks again.
    parsed = None
    while parsed is None:
        parsed = reconcile_answer(str(interrupt({"kind": "reconcile", "calls": calls})))
    decision, text = parsed
    for row in rows:
        await ledger.resolve(row.idempotency_key, decision, text)
    return {"outcome": "", "error": ""}


def route_after_plan_approval(state: WorkflowState) -> str:
    if state.decision == "revise":
        return "plan"
    if state.decision == "reject":
        return END
    return "execute" if state.plan else END


def route_after_tools(state: WorkflowState) -> str:
    return "reconcile" if state.outcome == "needs_reconciliation" else "execute"


def route_after_execute(state: WorkflowState) -> str:
    message = state.messages[-1] if state.messages else None
    if isinstance(message, AIMessage) and message.tool_calls:
        return "approve_tools" if any(needs_approval(c) for c in message.tool_calls) else "tools"
    return "execute" if len(state.results) < len(state.plan) else END
