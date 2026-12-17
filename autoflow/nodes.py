from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import default_retry_on, interrupt  # pyright: ignore[reportPrivateImportUsage]  # documented API, just not re-exported

from autoflow import audit, ledger, mcp_client
from autoflow.config import llm
from autoflow.execution import execute_call, stored_message
from autoflow.policy import check_call
from autoflow.prompts import EXECUTOR_PROMPT, FINISH_PROMPT, MALFORMED_PROMPT, PLANNER_PROMPT, REVISION_PROMPT
from autoflow.state import Plan, WorkflowState
from autoflow.tools import find_tool, is_egress, is_read_only, is_safe_to_repeat, is_untrusted

MAX_TOOL_ROUNDS = 6
MAX_PLAN_STEPS = 10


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


WRITE_REASON = "writes or changes data"
EGRESS_REASON = "can send data out, and untrusted content is already in this workflow"


def approval_reasons(message: AIMessage, tainted: bool) -> list[tuple[ToolCall, str]]:
    found = []
    for call in message.tool_calls:
        tool = find_tool(call["name"])
        # An unknown tool is refused in tools_node, so asking a human about it would only show them noise.
        if tool is None:
            continue
        if not is_read_only(tool):
            found.append((call, WRITE_REASON))
        elif tainted and is_egress(tool):
            found.append((call, EGRESS_REASON))
        # Calls run in order, so an untrusted result only taints the calls after it.
        tainted = tainted or is_untrusted(tool)
    return found


MODEL_OUTPUT_ERRORS = ("tool_use_failed", "json_validate_failed")


def is_model_output_error(exc: Exception) -> bool:
    # Groq answers a malformed generation with HTTP 400 and body {"error": {"code": ...}}; other SDKs flatten it to {"code": ...}.
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    return isinstance(body, dict) and body.get("code") in MODEL_OUTPUT_ERRORS


def is_transient(exc: Exception) -> bool:
    # LangGraph's default would also retry 400/401, which can never succeed. status_code keeps this provider-agnostic.
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        # A 400 for a malformed generation is a sampling failure: asking again usually works.
        return status in (408, 409, 429) or status >= 500 or (status == 400 and is_model_output_error(exc))
    return default_retry_on(exc)


def is_permanent(exc: Exception) -> bool:
    # A rejected request (bad key, bad request) can't be fixed by retrying or resuming, so it ends the workflow.
    # `not is_transient` excludes 408/409/429 and a 400 for a malformed generation, which stays resumable.
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and 400 <= status <= 499 and not is_transient(exc)


def fail(message: str) -> dict:
    return {"outcome": "failed", "error": message}


def rejected(exc: Exception) -> dict:
    # Only the status code goes into the error: the provider's message can echo the request or key details.
    return fail(f"LLM request rejected (HTTP {getattr(exc, 'status_code')})")


async def plan_node(state: WorkflowState) -> dict:
    revision = ""
    if state.feedback:
        revision = REVISION_PROMPT.format(plan="\n".join(state.plan), feedback=state.feedback)
    prompt = PLANNER_PROMPT.format(request=state.request, revision=revision, tools=tool_list())
    # json_schema uses the provider's native structured output; the default tool-calling mode can return None.
    try:
        plan = await llm.with_structured_output(Plan, method="json_schema").ainvoke(prompt)
    except Exception as e:
        if is_permanent(e):
            return rejected(e)
        raise
    if not isinstance(plan, Plan):
        raise ValueError("The planner returned no plan.")
    if not plan.steps:
        return fail("The plan is empty")
    if len(plan.steps) > MAX_PLAN_STEPS:
        return fail(f"The plan has {len(plan.steps)} steps; the limit is {MAX_PLAN_STEPS}")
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
    try:
        if at_cap:
            reply = await llm.ainvoke(conversation + [HumanMessage(FINISH_PROMPT)])
        else:
            model = llm.bind_tools(mcp_client.tools) if mcp_client.tools else llm
            reply = await model.ainvoke(conversation)
    except Exception as e:
        if is_permanent(e):
            return rejected(e)
        raise

    if isinstance(reply, AIMessage) and reply.tool_calls and not at_cap:
        # Answers are matched to calls by id; an empty id would make every empty-id call look answered at once.
        for call in reply.tool_calls:
            call["id"] = call["id"] or f"call_{uuid4().hex}"
        return {"messages": new + [reply], "tool_rounds": state.tool_rounds + 1}
    if isinstance(reply, AIMessage) and reply.invalid_tool_calls and not reply.tool_calls and not at_cap:
        # Providers send invalid calls back as assistant tool_calls, so each needs an id and a matching tool message.
        # The round count keeps a model that never repairs its call from looping.
        answers = []
        for bad in reply.invalid_tool_calls:
            bad["id"] = bad["id"] or f"call_{uuid4().hex}"
            answers.append(
                ToolMessage(
                    f"{MALFORMED_PROMPT} Error: {bad['error']}", tool_call_id=bad["id"], name=bad["name"], status="error"
                )
            )
        return {"messages": new + [reply] + answers, "tool_rounds": state.tool_rounds + 1}
    if not reply.text.strip():
        return fail(f"Step {len(state.results) + 1} produced an empty result")
    return {
        "results": state.results + [reply.text],
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "tool_rounds": 0,
    }


def approve_tools_node(state: WorkflowState) -> dict:
    message = last_ai_message(state)
    asking = approval_reasons(message, state.tainted) if message else []
    pending = [c for c, _ in asking]
    calls = [{"name": c["name"], "args": c["args"], "why": why} for c, why in asking]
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
    tainted = False
    for index, call in unanswered_calls(state, message):
        tool = find_tool(call["name"])
        if tool is None:
            await audit.record("tool_refused", workflow_id=workflow_id, reason="unknown tool", tool=call["name"])
            done.append(ToolMessage(f"Unknown tool: {call['name']}", tool_call_id=call["id"] or "", status="error"))
            continue
        if reason := await check_call(tool, call["args"]):
            # No args in the audit event: they may hold secrets.
            await audit.record("tool_refused", workflow_id=workflow_id, reason=reason, tool=call["name"])
            done.append(
                ToolMessage(f"Refused: {reason}", tool_call_id=call["id"] or "", name=call["name"], status="error")
            )
            continue
        if not message.id:
            raise ValueError("The AI message has no message id, so its tool calls can't be keyed in the ledger.")
        key = ledger.idempotency_key(workflow_id, message.id, index)
        row, created = await ledger.begin(
            key, workflow_id, len(state.results), call["name"], call["args"], write=not is_read_only(tool)
        )
        safe = is_safe_to_repeat(tool)
        action = ledger.next_action(row, created, safe)
        if action == "reuse":
            done.append(stored_message(row, call))
            tainted = tainted or is_untrusted(tool)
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
                tainted = tainted or is_untrusted(tool)
                continue
        # Later calls in the batch simply run after the human's decision; the LLM does not see the answer first.
        update = {"messages": done, "outcome": "needs_reconciliation", "error": f"{call['name']} may or may not have run"}
        return update | {"tainted": True} if tainted else update
    return {"messages": done, "tainted": True} if tainted else {"messages": done}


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


def route_after_plan(state: WorkflowState) -> str:
    return END if state.outcome == "failed" else "approve_plan"


def route_after_plan_approval(state: WorkflowState) -> str:
    if state.decision == "revise":
        return "plan"
    if state.decision == "reject":
        return END
    return "execute"


def route_after_tools(state: WorkflowState) -> str:
    return "reconcile" if state.outcome == "needs_reconciliation" else "execute"


def route_after_execute(state: WorkflowState) -> str:
    if state.outcome == "failed":
        return END
    message = state.messages[-1] if state.messages else None
    if isinstance(message, AIMessage) and message.tool_calls:
        return "approve_tools" if approval_reasons(message, state.tainted) else "tools"
    if state.messages:
        return "execute"
    return "execute" if len(state.results) < len(state.plan) else END
