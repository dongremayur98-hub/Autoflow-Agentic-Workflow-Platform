from langgraph.graph import END
from langgraph.types import interrupt

from autoflow.config import llm
from autoflow.prompts import EXECUTOR_PROMPT, PLANNER_PROMPT, REVISION_PROMPT
from autoflow.state import Plan, WorkflowState


async def plan_node(state: WorkflowState) -> dict:
    revision = ""
    if state.feedback:
        revision = REVISION_PROMPT.format(plan="\n".join(state.plan), feedback=state.feedback)
    prompt = PLANNER_PROMPT.format(request=state.request, revision=revision)
    # json_schema uses the provider's native structured output; the default tool-calling mode can return None.
    plan = await llm.with_structured_output(Plan, method="json_schema").ainvoke(prompt)
    if not isinstance(plan, Plan):
        raise ValueError("The planner returned no plan.")
    return {"plan": plan.steps, "results": [], "decision": "", "feedback": ""}


def approve_node(state: WorkflowState) -> dict:
    # The node re-runs from the top on resume, so nothing with side effects goes before interrupt().
    answer = str(interrupt({"request": state.request, "plan": state.plan})).strip()
    if answer.lower() in ("yes", "y"):
        return {"decision": "approve"}
    if answer.lower() in ("no", "n"):
        return {"decision": "reject"}
    return {"decision": "revise", "feedback": answer}


async def execute_node(state: WorkflowState) -> dict:
    step = state.plan[len(state.results)]
    previous = "\n".join(state.results) or "None yet."
    response = await llm.ainvoke(EXECUTOR_PROMPT.format(request=state.request, step=step, previous=previous))
    return {"results": state.results + [response.text]}


def route_after_approval(state: WorkflowState) -> str:
    if state.decision == "revise":
        return "plan"
    if state.decision == "reject":
        return END
    return route_after_execute(state)


def route_after_execute(state: WorkflowState) -> str:
    return "execute" if len(state.results) < len(state.plan) else END
