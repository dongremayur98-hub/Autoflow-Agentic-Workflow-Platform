from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, StateSnapshot
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

import autoflow.mcp_client
from autoflow import approvals, audit, execution, ledger
from autoflow.policy import ArgRule, ToolPolicy
from autoflow.db import engine
from autoflow.models import Approval, ToolExecution
from autoflow.graph import builder, config_for, run_graph, workflow_status
from autoflow.nodes import MAX_PLAN_STEPS, MAX_TOOL_ROUNDS, is_permanent, is_transient, tools_node
from autoflow.prompts import MALFORMED_PROMPT
from autoflow.state import WorkflowState
from tests.helpers import answer_pending

pytestmark = pytest.mark.anyio


# On `database`: the approval nodes keep every approval in the approvals table.
@pytest.fixture
def graph(database):
    return builder.compile(checkpointer=InMemorySaver())


async def start(graph, request: str):
    config = config_for(uuid4().hex)
    return config, await graph.ainvoke(WorkflowState(request=request), config)


async def answer(graph, config, text: str) -> dict:
    return await answer_pending(config, text, graph=graph)


async def test_pauses_with_plan(fake, graph):
    _, result = await start(graph, "do x")
    assert result["__interrupt__"][0].value["kind"] == "plan"
    assert result["__interrupt__"][0].value["plan"] == ["research the market", "write the memo"]
    assert fake.step_prompts == []


async def test_approve_runs_every_step_in_order(fake, graph):
    config, _ = await start(graph, "do x")
    result = await answer(graph, config, " Yes ")
    assert "__interrupt__" not in result
    assert result["results"] == ["result 1", "result 2"]
    assert "research the market" in fake.step_prompts[0]
    assert "write the memo" in fake.step_prompts[1]
    assert "result 1" in fake.step_prompts[1]


async def test_reject_ends_without_executing(fake, graph):
    config, _ = await start(graph, "do x")
    result = await answer(graph, config, "no")
    assert result["decision"] == "reject"
    assert result["results"] == []
    assert fake.step_prompts == []


async def test_revise_replans_with_feedback(fake, graph):
    config, _ = await start(graph, "do x")
    result = await answer(graph, config, "add a review step")
    assert "__interrupt__" in result
    assert len(fake.plan_prompts) == 2
    assert "add a review step" in fake.plan_prompts[1]
    assert "research the market" in fake.plan_prompts[1]
    assert "add a review step" not in fake.plan_prompts[0]


async def test_empty_plan_fails_before_asking_for_approval(fake, graph):
    fake.steps = []
    config, result = await start(graph, "do x")
    snapshot = await graph.aget_state(config)
    assert "__interrupt__" not in result
    assert workflow_status(snapshot) == "failed"
    assert "empty" in snapshot.values["error"]
    assert fake.step_prompts == []


async def test_plan_over_the_step_limit_fails(fake, graph):
    fake.steps = [f"step {i}" for i in range(MAX_PLAN_STEPS + 1)]
    config, result = await start(graph, "do x")
    snapshot = await graph.aget_state(config)
    assert "__interrupt__" not in result
    assert workflow_status(snapshot) == "failed"
    assert str(MAX_PLAN_STEPS) in snapshot.values["error"]


async def test_plan_at_the_step_limit_is_accepted(fake, graph):
    fake.steps = [f"step {i}" for i in range(MAX_PLAN_STEPS)]
    config, _ = await start(graph, "do x")
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"


async def test_threads_are_independent(fake, graph):
    c1, _ = await start(graph, "one")
    c2, _ = await start(graph, "two")
    await answer(graph, c2, "no")
    result = await answer(graph, c1, "yes")
    assert result["request"] == "one"
    assert len(result["results"]) == 2


async def test_missing_plan_raises_clear_error(fake, graph):
    fake.steps = None
    with pytest.raises(ValueError, match="no plan"):
        await start(graph, "do x")


async def test_status_awaiting_then_completed(fake, graph):
    config, _ = await start(graph, "do x")
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"
    await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_status_rejected(fake, graph):
    config, _ = await start(graph, "do x")
    await answer(graph, config, "no")
    assert workflow_status(await graph.aget_state(config)) == "rejected"


async def test_status_not_found(graph):
    config: RunnableConfig = {"configurable": {"thread_id": "nope"}}
    assert workflow_status(await graph.aget_state(config)) == "not found"


async def test_status_stopped_when_step_fails(fake, graph):
    fake.fail_on_step = RuntimeError
    config, _ = await start(graph, "do x")
    with pytest.raises(RuntimeError):
        await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "stopped"


class HttpError(Exception):
    def __init__(self, status_code: int, body: object = None):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body = body


def groq_body(code: str) -> dict:
    # The shape groq's APIStatusError.body has: the decoded JSON response, error nested under "error".
    return {"error": {"message": "Failed to call a function.", "type": "invalid_request_error", "code": code}}


def test_lease_lost_is_never_retried():
    from autoflow.workflows import LeaseLost

    assert is_transient(LeaseLost("gone")) is False


@pytest.mark.parametrize("code", ["tool_use_failed", "json_validate_failed"])
@pytest.mark.parametrize("body_of", [groq_body, lambda code: {"code": code}], ids=["nested", "flat"])
def test_model_output_failures_are_transient_not_permanent(code, body_of):
    exc = HttpError(400, body_of(code))
    assert is_transient(exc) is True
    assert is_permanent(exc) is False


@pytest.mark.parametrize("body", [None, "plain text", [], {"error": "oops"}, {"error": {"code": None}}, groq_body("invalid_api_key")])
def test_other_client_errors_stay_permanent(body):
    exc = HttpError(400, body)
    assert is_transient(exc) is False
    assert is_permanent(exc) is True


async def test_planner_retries_a_malformed_generation(fake, graph):
    fake.failures = [HttpError(400, groq_body("json_validate_failed"))]
    config, _ = await start(graph, "do x")
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"
    assert fake.attempts == 2


async def test_planner_malformed_generation_that_keeps_failing_is_resumable(fake, graph):
    fake.failures = [HttpError(400, groq_body("json_validate_failed"))] * 3
    config = config_for(uuid4().hex)
    with pytest.raises(HttpError):
        await graph.ainvoke(WorkflowState(request="do x"), config)
    assert fake.attempts == 3
    assert workflow_status(await graph.aget_state(config)) == "stopped"
    await graph.ainvoke(None, config)
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"


async def test_step_malformed_generation_that_keeps_failing_is_resumable(fake, graph):
    config, _ = await start(graph, "do x")
    fake.failures = [HttpError(400, groq_body("tool_use_failed"))] * 3
    with pytest.raises(HttpError):
        await answer(graph, config, "yes")
    assert fake.attempts == 4  # 1 planner call + 3 failed execute attempts
    assert workflow_status(await graph.aget_state(config)) == "stopped"
    await graph.ainvoke(None, config)
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "completed"
    assert len(snapshot.values["results"]) == 2


@pytest.mark.parametrize(
    "code, expected",
    [(408, True), (429, True), (500, True), (503, True), (400, False), (401, False), (404, False)],
)
def test_is_transient_by_status_code(code, expected):
    assert is_transient(HttpError(code)) is expected


def test_is_transient_without_status_code():
    assert is_transient(Exception("network down")) is True
    assert is_transient(RuntimeError("bug")) is False


async def test_planner_retries_a_rate_limit(fake, graph):
    fake.failures = [HttpError(429)]
    config, _ = await start(graph, "do x")
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"
    assert fake.attempts == 2


async def test_execute_retries_a_server_error(fake, graph):
    config, _ = await start(graph, "do x")
    fake.failures = [HttpError(503)]
    await answer(graph, config, "yes")
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "completed"
    assert len(snapshot.values["results"]) == 2
    assert fake.attempts == 4  # 1 planner call + 1 failed execute + 1 success per step


async def test_client_error_fails_the_workflow_without_retrying(fake, graph):
    fake.failures = [HttpError(401)]
    config, _ = await start(graph, "do x")
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "failed"
    assert snapshot.values["error"] == "LLM request rejected (HTTP 401)"
    assert fake.attempts == 1


async def test_client_error_during_execution_fails_the_workflow(fake, graph):
    config, _ = await start(graph, "do x")
    fake.failures = [HttpError(400)]
    await answer(graph, config, "yes")
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "failed"
    assert "400" in snapshot.values["error"]
    assert snapshot.values["results"] == []
    assert fake.attempts == 2


@pytest.mark.parametrize("code, expected", [(400, True), (401, True), (499, True), (408, False), (409, False), (429, False), (500, False)])
def test_is_permanent_by_status_code(code, expected):
    assert is_permanent(HttpError(code)) is expected


def test_is_permanent_needs_an_integer_status_code():
    assert is_permanent(RuntimeError("bug")) is False
    assert is_permanent(Exception("network down")) is False


async def test_server_error_that_exhausts_retries_is_still_resumable(fake, graph):
    config, _ = await start(graph, "do x")
    fake.failures = [HttpError(503)] * 3
    with pytest.raises(HttpError):
        await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "stopped"
    assert fake.attempts == 4  # 1 planner call + 3 failed execute attempts


async def test_resume_continues_from_the_failed_step(fake, graph):
    config, _ = await start(graph, "do x")
    fake.fail_on_step = RuntimeError
    with pytest.raises(RuntimeError):
        await answer(graph, config, "yes")
    fake.fail_on_step = None
    await graph.ainvoke(None, config)
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "completed"
    assert len(snapshot.values["results"]) == 2


async def test_resume_does_not_redo_finished_steps(fake, graph):
    config, _ = await start(graph, "do x")
    fake.failures = [None, RuntimeError("down")]  # step 1 works, step 2 fails
    with pytest.raises(RuntimeError):
        await answer(graph, config, "yes")
    await graph.ainvoke(None, config)
    snapshot = await graph.aget_state(config)
    assert snapshot.values["results"] == ["result 1", "result 2"]
    assert len(fake.step_prompts) == 2


async def test_resume_does_not_rerun_a_tool_that_already_ran(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1")), AIMessage("saved it")]
    config, _ = await approved(graph)
    fake.failures = [RuntimeError("down")]  # the LLM call right after the tool ran
    with pytest.raises(RuntimeError):
        await answer(graph, config, "yes")
    await graph.ainvoke(None, config)
    assert fake_tools == [("save", {"text": "x"})]
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def stop_in_tool_batch(fake, graph, crash, batch):
    fake.steps = ["save it"]
    fake.replies = [calls(*batch), AIMessage("done")]
    config, _ = await start(graph, "do x")
    with pytest.raises(crash):
        result = await answer(graph, config, "yes")  # approves the plan
        if "__interrupt__" in result:
            await answer(graph, config, "yes")  # approves the write
    return config


async def test_crash_after_a_write_does_not_rerun_it_on_resume(fake, fake_tools, crash_once, graph):
    batch = [tc("save", {"text": "x"}, "1"), tc("crash", {}, "2")]
    config = await stop_in_tool_batch(fake, graph, crash_once, batch)
    assert workflow_status(await graph.aget_state(config)) == "stopped"
    assert fake_tools == [("save", {"text": "x"})]
    await graph.ainvoke(None, config)
    assert fake_tools == [("save", {"text": "x"})]
    save_row, crash_row = await ledger_rows(config)
    assert (save_row.status, save_row.attempt) == (ledger.SUCCEEDED, 1)
    assert (crash_row.status, crash_row.attempt) == (ledger.SUCCEEDED, 2)
    assert [m.content for m in tool_messages(fake)] == ["saved", "ok"]
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_read_only_batch_interrupted_midway_resumes_without_asking(fake, fake_tools, crash_once, graph):
    batch = [tc("lookup", {"q": "a"}, "1"), tc("crash", {}, "2")]
    config = await stop_in_tool_batch(fake, graph, crash_once, batch)
    assert (await graph.aget_state(config)).next == ("tools",)
    assert fake_tools == [("lookup", {"q": "a"})]
    await graph.ainvoke(None, config)
    assert fake_tools == [("lookup", {"q": "a"})]  # the finished call was reused from the ledger, not re-run
    assert workflow_status(await graph.aget_state(config)) == "completed"


def tc(name: str, args: dict, id: str) -> dict:
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def calls(*tool_calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(tool_calls))


def tool_messages(fake) -> list[ToolMessage]:
    return [m for m in fake.messages_seen[-1] if isinstance(m, ToolMessage)]


async def approved(graph):
    config, _ = await start(graph, "do x")
    return config, await answer(graph, config, "yes")


async def test_read_only_tool_runs_without_approval(fake, fake_tools, graph):
    fake.steps = ["research"]
    fake.replies = [calls(tc("lookup", {"q": "acme"}, "1")), AIMessage("brief done")]
    _, result = await approved(graph)
    assert "__interrupt__" not in result
    assert result["results"] == ["brief done"]
    assert fake_tools == [("lookup", {"q": "acme"})]


async def test_write_tool_pauses_with_only_pending_calls(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("lookup", {"q": "a"}, "1"), tc("save", {"text": "x"}, "2"))]
    _, result = await approved(graph)
    pending = result["__interrupt__"][0].value
    assert pending == {
        "kind": "tool",
        "tool_calls": [{"name": "save", "args": {"text": "x"}, "why": "writes or changes data"}],
        "approval_id": pending["approval_id"],
        "payload_hash": pending["payload_hash"],
    }
    assert fake_tools == []


async def test_approved_write_tool_runs(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1")), AIMessage("saved it")]
    config, _ = await approved(graph)
    result = await answer(graph, config, "yes")
    assert fake_tools == [("save", {"text": "x"})]
    assert result["results"] == ["saved it"]
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_denied_write_tool_tells_llm_and_read_only_still_runs(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("lookup", {"q": "a"}, "1"), tc("save", {"text": "x"}, "2")), AIMessage("did not save")]
    config, _ = await approved(graph)
    result = await answer(graph, config, "not now")
    assert fake_tools == [("lookup", {"q": "a"})]
    denial = next(m for m in tool_messages(fake) if m.tool_call_id == "2")
    assert denial.content == (
        "Denied by the user: not now. Don't try this action again. "
        "Finish the step without it and say in your result that it wasn't done."
    )
    assert denial.status == "error"
    assert result["results"] == ["did not save"]


async def test_plain_no_on_a_tool_is_a_rejection_without_feedback(fake, fake_tools, graph):
    # Same mapping as the CLI: "no" carries no feedback, so the LLM is told "rejected".
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1")), AIMessage("did not save")]
    config, _ = await approved(graph)
    await answer(graph, config, "no")
    [denial] = tool_messages(fake)
    assert str(denial.content).startswith("Denied by the user: rejected. ")
    [row] = [r for r in await approvals_for(config) if r.kind == approvals.TOOL_BATCH]
    assert (row.status, row.feedback) == (approvals.REJECTED, "")


async def test_unknown_tool_is_refused_and_audited(fake, fake_tools, graph):
    fake.steps = ["x"]
    fake.replies = [calls(tc("nope", {}, "1")), AIMessage("done")]
    config, result = await approved(graph)
    assert "__interrupt__" not in result
    [error] = tool_messages(fake)
    assert error.content == "Unknown tool: nope" and error.status == "error"
    assert result["results"] == ["done"]
    [event] = await audit.events("tool_refused")
    assert event.detail == {"reason": "unknown tool", "tool": "nope"}
    async with AsyncSession(engine) as session:
        assert (await session.scalars(select(ToolExecution))).all() == []


async def test_unknown_tool_name_is_sanitised_in_the_audit(fake, fake_tools, graph):
    fake.steps = ["x"]
    name = "evil name<script>\n" + "x" * 100
    fake.replies = [calls(tc(name, {}, "1")), AIMessage("done")]
    await approved(graph)
    [event] = await audit.events("tool_refused")
    assert event.detail == {"reason": "unknown tool", "tool": ("evilnamescript" + "x" * 100)[:64]}


async def test_refused_call_is_audited_without_running(fake, fake_tools, monkeypatch, graph):
    ran = []

    def fetch(url: str) -> str:
        """Fetch."""
        ran.append(url)
        return "page"

    policy = ToolPolicy(klass="read", args={"url": ArgRule(schemes=("https",))})
    tool = StructuredTool.from_function(fetch, metadata={"readOnlyHint": True, "policy": policy})
    monkeypatch.setattr(autoflow.mcp_client, "tools", [tool])
    fake.steps = ["x"]
    fake.replies = [calls(tc("fetch", {"url": "http://secret.example/?token=abc"}, "1")), AIMessage("done")]
    config, result = await approved(graph)
    [error] = tool_messages(fake)
    assert str(error.content).startswith("Refused: ") and error.status == "error"
    assert ran == [] and result["results"] == ["done"]
    [event] = await audit.events("tool_refused")
    assert event.detail["tool"] == "fetch" and "scheme" in event.detail["reason"]
    assert "args" not in event.detail and "token" not in str(event.detail)
    async with AsyncSession(engine) as session:
        assert (await session.scalars(select(ToolExecution))).all() == []


async def test_failing_tool_becomes_error_message(fake, fake_tools, graph):
    fake.steps = ["x"]
    fake.replies = [calls(tc("boom", {}, "1")), AIMessage("done anyway")]
    config, _ = await approved(graph)
    [error] = tool_messages(fake)
    assert error.content == "Tool failed: RuntimeError: connection lost" and error.status == "error"
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_tool_round_cap_forces_final_answer(fake, fake_tools, graph):
    fake.steps = ["x"]
    fake.replies = [calls(tc("lookup", {"q": "a"}, str(i))) for i in range(6)] + [AIMessage("final")]
    _, result = await approved(graph)
    assert result["results"] == ["final"]
    assert fake.bound_calls == 6


async def test_messages_reset_between_steps(fake, fake_tools, graph):
    fake.replies = [calls(tc("lookup", {"q": "a"}, "1")), AIMessage("step one done"), AIMessage("step two done")]
    _, result = await approved(graph)
    assert result["results"] == ["step one done", "step two done"]
    assert len(fake.messages_seen[-1]) == 1


async def test_long_tool_heavy_run_is_not_cut_off(fake, fake_tools, graph):
    fake.steps = ["a", "b", "c", "d"]
    fake.replies = [
        reply
        for _ in range(4)
        for reply in [calls(tc("lookup", {"q": "x"}, str(i))) for i in range(3)] + [AIMessage("ok")]
    ]
    _, result = await approved(graph)
    assert result["results"] == ["ok", "ok", "ok", "ok"]


async def test_planner_prompt_lists_tools(fake, fake_tools, graph):
    await start(graph, "do x")
    assert "- lookup: Look something up." in fake.plan_prompts[0]
    assert "- save: Save text." in fake.plan_prompts[0]


async def test_whitespace_reply_fails_the_step_instead_of_completing(fake, graph):
    fake.replies = [AIMessage("result 1"), AIMessage("   ")]
    config, _ = await approved(graph)
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "failed"
    assert snapshot.values["results"] == ["result 1"]
    assert len(snapshot.values["results"]) < len(snapshot.values["plan"])
    assert snapshot.values["error"] == "Step 2 produced an empty result"


def malformed(id: str | None = "1", name: str = "save") -> AIMessage:
    bad = {"name": name, "args": "{bad", "id": id, "error": "bad json", "type": "invalid_tool_call"}
    return AIMessage(content="", invalid_tool_calls=[bad])


def assert_every_call_answered(messages: list) -> None:
    # Providers reject an assistant tool call that has no tool message with the same id.
    for i, message in enumerate(messages):
        if not isinstance(message, AIMessage):
            continue
        ids = [c["id"] for c in message.tool_calls + message.invalid_tool_calls]
        assert all(ids), ids
        answered = {m.tool_call_id for m in messages[i + 1 :] if isinstance(m, ToolMessage)}
        assert set(ids) <= answered, (ids, answered)


@pytest.mark.parametrize("id", ["1", None, ""])
async def test_malformed_tool_call_gets_a_repair_round(fake, fake_tools, graph, id):
    fake.steps = ["save it"]
    fake.replies = [malformed(id), AIMessage("repaired")]
    config, _ = await approved(graph)
    assert workflow_status(await graph.aget_state(config)) == "completed"
    answers = [m for m in fake.messages_seen[1] if isinstance(m, ToolMessage)]
    assert len(answers) == 1
    assert answers[0].status == "error"
    assert answers[0].name == "save"
    assert MALFORMED_PROMPT in answers[0].content
    assert "bad json" in answers[0].content
    assert not any(isinstance(m, HumanMessage) and m.content == MALFORMED_PROMPT for m in fake.messages_seen[1])
    assert_every_call_answered(fake.messages_seen[1])
    assert (await graph.aget_state(config)).values["results"] == ["repaired"]


async def test_every_malformed_call_in_one_reply_is_answered(fake, fake_tools, graph):
    fake.steps = ["save it"]
    two = malformed(None)
    two.invalid_tool_calls.append({"name": "lookup", "args": "{", "id": "x", "error": "bad", "type": "invalid_tool_call"})
    fake.replies = [two, AIMessage("repaired")]
    config, _ = await approved(graph)
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert len([m for m in fake.messages_seen[1] if isinstance(m, ToolMessage)]) == 2
    assert_every_call_answered(fake.messages_seen[1])


async def test_repair_after_a_valid_round_keeps_every_call_answered(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("lookup", {"q": "a"}, "1")), malformed(None), AIMessage("repaired")]
    config, _ = await approved(graph)
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert_every_call_answered(fake.messages_seen[2])
    assert fake_tools == [("lookup", {"q": "a"})]


async def test_malformed_tool_calls_forever_fail_at_the_round_cap(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [malformed(str(i)) for i in range(MAX_TOOL_ROUNDS + 4)]
    config, _ = await approved(graph)
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "failed"
    assert snapshot.values["results"] == []
    assert fake.bound_calls == MAX_TOOL_ROUNDS


def snapshot_of(values: dict, next: tuple = ()) -> StateSnapshot:
    return StateSnapshot(
        values=values, next=next, config={}, metadata=None, created_at=None, parent_config=None, tasks=(), interrupts=()
    )


async def test_status_is_failed_for_a_finished_graph_with_missing_results():
    values = {"request": "x", "plan": ["a", "b"], "results": ["r"], "decision": "approve"}
    assert workflow_status(snapshot_of(values)) == "failed"


async def test_status_is_failed_when_the_outcome_says_so():
    values = {"request": "x", "plan": ["a"], "results": [], "decision": "approve", "outcome": "failed"}
    assert workflow_status(snapshot_of(values)) == "failed"


async def test_status_stopped_wins_over_missing_results():
    values = {"request": "x", "plan": ["a", "b"], "results": ["r"], "decision": "approve"}
    assert workflow_status(snapshot_of(values, next=("execute",))) == "stopped"


def thread_of(config: RunnableConfig) -> str:
    return config.get("configurable", {})["thread_id"]


async def ledger_rows(config: RunnableConfig) -> list[ToolExecution]:
    async with AsyncSession(engine) as session:
        rows = await session.scalars(
            select(ToolExecution).where(ToolExecution.workflow_id == thread_of(config)).order_by(ToolExecution.id)
        )
        return list(rows)


@pytest.fixture
def quick_timeout(monkeypatch):
    monkeypatch.setattr(execution, "TOOL_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(execution, "BACKOFF_BASE", 0.001)


async def left_unknown(fake, graph):
    # The save runs, then recording its success fails; the resume finds the row still `started`.
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1")), AIMessage("step done")]
    config, _ = await approved(graph)
    with pytest.raises(RuntimeError, match="database down"):
        await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "stopped"
    result = await graph.ainvoke(None, config)
    return config, result


async def test_write_left_started_pauses_for_reconciliation_on_resume(fake, ledger_tools, finish_fails_once, graph):
    config, result = await left_unknown(fake, graph)
    assert result["__interrupt__"][0].value == {"kind": "reconcile", "calls": [{"tool": "save", "args": {"text": "x"}}]}
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "needs reconciliation"
    assert snapshot.values["outcome"] == "needs_reconciliation"
    assert snapshot.values["error"] == "save may or may not have run"
    assert ledger_tools.calls == [("save", {"text": "x"})]
    [row] = await ledger_rows(config)
    assert row.status == ledger.OUTCOME_UNKNOWN


async def test_reconcile_done_uses_the_given_result_and_never_calls_the_tool(fake, ledger_tools, finish_fails_once, graph):
    config, _ = await left_unknown(fake, graph)
    result = await answer(graph, config, "Done saved as note 7")
    assert "saved as note 7" in fake.step_prompts[-1]
    assert ledger_tools.calls == [("save", {"text": "x"})]
    assert result["results"] == ["step done"]
    assert (result["outcome"], result["error"]) == ("", "")
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "completed"
    [row] = await ledger_rows(config)
    assert (row.status, row.result) == (ledger.SUCCEEDED, "saved as note 7")


async def test_reconcile_skip_tells_the_llm_it_was_not_done(fake, ledger_tools, finish_fails_once, graph):
    config, _ = await left_unknown(fake, graph)
    await answer(graph, config, "skip")
    [message] = tool_messages(fake)
    assert message.status == "error" and "not done" in str(message.content)
    assert ledger_tools.calls == [("save", {"text": "x"})]
    assert workflow_status(await graph.aget_state(config)) == "completed"
    [row] = await ledger_rows(config)
    assert row.status == ledger.SKIPPED


async def test_reconcile_retry_runs_the_write_once_more(fake, ledger_tools, finish_fails_once, graph):
    config, _ = await left_unknown(fake, graph)
    await answer(graph, config, "retry")
    assert ledger_tools.calls == [("save", {"text": "x"}), ("save", {"text": "x"})]
    assert [m.content for m in tool_messages(fake)] == ["saved"]
    assert workflow_status(await graph.aget_state(config)) == "completed"
    [row] = await ledger_rows(config)
    assert (row.status, row.attempt) == (ledger.SUCCEEDED, 2)


async def test_reconcile_asks_again_on_a_bad_answer(fake, ledger_tools, finish_fails_once, graph):
    config, _ = await left_unknown(fake, graph)
    for bad in ("maybe", "done", "done   "):
        result = await answer(graph, config, bad)
        assert result["__interrupt__"][0].value["kind"] == "reconcile"
        assert workflow_status(await graph.aget_state(config)) == "needs reconciliation"
        assert ledger_tools.calls == [("save", {"text": "x"})]
        [row] = await ledger_rows(config)
        assert row.status == ledger.OUTCOME_UNKNOWN
    await answer(graph, config, "SKIP")
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_timeout_after_write_stops_for_reconciliation(fake, ledger_tools, quick_timeout, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("slow_save", {"text": "x"}, "1")), AIMessage("step done")]
    config, _ = await approved(graph)
    result = await answer(graph, config, "yes")
    assert result["__interrupt__"][0].value == {
        "kind": "reconcile", "calls": [{"tool": "slow_save", "args": {"text": "x"}}]
    }
    assert workflow_status(await graph.aget_state(config)) == "needs reconciliation"
    assert ledger_tools.invocations["slow_save"] == 1
    assert ledger_tools.calls == [("slow_save", {"text": "x"})]


async def test_idempotent_write_that_times_out_is_retried_and_saved_once(fake, ledger_tools, quick_timeout, graph):
    ledger_tools.slow_first = True
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save_once", {"text": "x"}, "1")), AIMessage("step done")]
    config, _ = await approved(graph)
    await answer(graph, config, "yes")
    assert ledger_tools.calls == [("save_once", {"text": "x"})]
    assert ledger_tools.invocations["save_once"] == 2
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_two_identical_calls_in_one_batch_both_run(fake, ledger_tools, graph):
    fake.steps = ["save it twice"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1"), tc("save", {"text": "x"}, "2")), AIMessage("step done")]
    config, _ = await approved(graph)
    await answer(graph, config, "yes")
    assert ledger_tools.calls == [("save", {"text": "x"}), ("save", {"text": "x"})]
    assert len({r.idempotency_key for r in await ledger_rows(config)}) == 2
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_empty_provider_call_ids_still_get_distinct_keys(fake, ledger_tools, graph):
    fake.steps = ["look twice"]
    fake.replies = [calls(tc("lookup", {"q": "a"}, ""), tc("lookup", {"q": "a"}, "")), AIMessage("step done")]
    config, _ = await approved(graph)
    assert ledger_tools.invocations["lookup"] == 2
    assert len({r.idempotency_key for r in await ledger_rows(config)}) == 2
    ids = [m.tool_call_id for m in tool_messages(fake)]
    assert all(ids) and len(set(ids)) == 2
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_reconcile_with_empty_call_ids_still_runs_the_retry(fake, ledger_tools, quick_timeout, graph):
    fake.steps = ["save twice"]
    fake.replies = [calls(tc("save", {"text": "a"}, ""), tc("slow_save", {"text": "b"}, "")), AIMessage("step done")]
    config, _ = await approved(graph)
    await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "needs reconciliation"
    result = await answer(graph, config, "retry")
    assert ledger_tools.invocations["slow_save"] == 2
    assert result["__interrupt__"][0].value["kind"] == "reconcile"  # the retry timed out too
    await answer(graph, config, "done saved as b")
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert len({r.idempotency_key for r in await ledger_rows(config)}) == 2
    messages = tool_messages(fake)
    assert [m.content for m in messages] == ["saved", "saved as b"]
    ids = [m.tool_call_id for m in messages]
    assert all(ids) and len(set(ids)) == 2


async def test_run_graph_asks_for_synchronous_checkpoints():
    class Stub:
        async def ainvoke(self, payload, config, **kwargs):
            self.kwargs = kwargs
            return {}

    stub = Stub()
    await run_graph(stub, None, config_for("w1"))  # type: ignore[arg-type]
    assert stub.kwargs == {"durability": "sync"}


async def test_run_graph_runs_a_real_graph(fake, graph):
    config = config_for(uuid4().hex)
    paused = await run_graph(graph, WorkflowState(request="do x"), config)
    assert paused["__interrupt__"][0].value["kind"] == "plan"
    pending = paused["__interrupt__"][0].value
    await approvals.decide(pending["approval_id"], thread_of(config), "approve", pending["payload_hash"], "alice")
    done = await run_graph(graph, Command(resume="decided"), config)
    assert done["results"] == ["result 1", "result 2"]


async def test_nul_in_a_read_only_tool_result_does_not_jam_the_workflow(fake, fake_tools, graph):
    fake.steps = ["look it up"]
    fake.replies = [calls(tc("lookup", {"q": "a\x00b"}, "1")), AIMessage("done")]
    config, _ = await approved(graph)
    assert workflow_status(await graph.aget_state(config)) == "completed"
    (row,) = await ledger_rows(config)
    assert (row.status, row.args, row.result) == (ledger.SUCCEEDED, {"q": "ab"}, "found ab")


async def test_nul_in_a_write_tools_args_works(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save", {"text": "x\x00y"}, "1")), AIMessage("done")]
    config, _ = await approved(graph)
    await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "completed"
    (row,) = await ledger_rows(config)
    assert (row.status, row.args) == (ledger.SUCCEEDED, {"text": "xy"})


async def test_an_ai_message_without_an_id_is_refused_instead_of_keyed_with_empty_string(fake, fake_tools):
    message = calls(tc("lookup", {"q": "a"}, "1"))
    message.id = None
    state = WorkflowState(request="x", messages=[message])
    with pytest.raises(ValueError, match="message id"):
        await tools_node(state, config_for(uuid4().hex))


async def test_secret_in_a_mistyped_arg_is_not_leaked(fake, fake_tools, monkeypatch, graph):
    async def run(**kwargs) -> str:
        return ""

    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    tool = StructuredTool(name="count", description="d", args_schema=schema, coroutine=run, metadata={"readOnlyHint": True})
    monkeypatch.setattr(autoflow.mcp_client, "tools", [tool])
    fake.steps = ["x"]
    fake.replies = [calls(tc("count", {"n": "sk-SECRET-123"}, "1")), AIMessage("done")]
    await approved(graph)
    [error] = tool_messages(fake)
    [event] = await audit.events("tool_refused")
    assert "sk-SECRET-123" not in str(error.content) and "sk-SECRET-123" not in str(event.detail)
    assert str(error.content).startswith("Refused: Invalid arguments")


EGRESS_WHY = "can send data out, and untrusted content is already in this workflow"


@pytest.fixture
def taint_tools(fake_tools):
    sent: list[str] = []

    def untrusted_read() -> str:
        """Reads the web."""
        return "page text"

    def private_read() -> str:
        """Reads private data."""
        return "secret"

    def send(text: str) -> str:
        """Sends data out."""
        sent.append(text)
        return "sent"

    web = ToolPolicy(klass="read", untrusted=True, egress=True)
    out = ToolPolicy(klass="read", egress=True)
    autoflow.mcp_client.tools.extend(
        [
            StructuredTool.from_function(untrusted_read, metadata={"policy": web, "readOnlyHint": True}),
            StructuredTool.from_function(private_read, metadata={"policy": ToolPolicy(klass="read"), "readOnlyHint": True}),
            StructuredTool.from_function(send, metadata={"policy": out, "readOnlyHint": True}),
        ]
    )
    return sent


async def test_first_untrusted_call_runs_without_approval(fake, taint_tools, graph):
    fake.steps = ["read"]
    fake.replies = [calls(tc("untrusted_read", {}, "1")), AIMessage("done")]
    config, result = await approved(graph)
    assert "__interrupt__" not in result
    assert result["tainted"] is True


async def test_egress_call_after_untrusted_output_needs_approval(fake, taint_tools, graph):
    fake.steps = ["send"]
    fake.replies = [calls(tc("untrusted_read", {}, "1")), calls(tc("send", {"text": "x"}, "2")), AIMessage("done")]
    _, result = await approved(graph)
    pending = result["__interrupt__"][0].value
    assert pending == {
        "kind": "tool",
        "tool_calls": [{"name": "send", "args": {"text": "x"}, "why": EGRESS_WHY}],
        "approval_id": pending["approval_id"],
        "payload_hash": pending["payload_hash"],
    }
    assert taint_tools == []


async def test_egress_call_without_taint_runs_freely(fake, taint_tools, graph):
    fake.steps = ["send"]
    fake.replies = [calls(tc("send", {"text": "x"}, "1")), AIMessage("done")]
    _, result = await approved(graph)
    assert "__interrupt__" not in result
    assert taint_tools == ["x"]


async def test_taint_persists_into_the_next_step(fake, taint_tools, graph):
    fake.replies = [
        calls(tc("untrusted_read", {}, "1")),
        AIMessage("step 1 done"),
        calls(tc("send", {"text": "x"}, "2")),
        AIMessage("step 2 done"),
    ]
    _, result = await approved(graph)
    assert result["__interrupt__"][0].value["tool_calls"][0]["why"] == EGRESS_WHY
    assert taint_tools == []


async def test_untrusted_then_egress_in_one_batch_asks_for_the_second_only(fake, taint_tools, graph):
    fake.steps = ["send"]
    fake.replies = [calls(tc("untrusted_read", {}, "1"), tc("send", {"text": "x"}, "2")), AIMessage("done")]
    _, result = await approved(graph)
    assert [c["name"] for c in result["__interrupt__"][0].value["tool_calls"]] == ["send"]


async def test_egress_before_untrusted_in_one_batch_runs_freely(fake, taint_tools, graph):
    fake.steps = ["send"]
    fake.replies = [calls(tc("send", {"text": "x"}, "1"), tc("untrusted_read", {}, "2")), AIMessage("done")]
    _, result = await approved(graph)
    assert "__interrupt__" not in result
    assert taint_tools == ["x"]


async def test_read_only_non_egress_call_after_taint_runs_freely(fake, taint_tools, graph):
    fake.steps = ["read"]
    fake.replies = [calls(tc("untrusted_read", {}, "1")), calls(tc("private_read", {}, "2")), AIMessage("done")]
    _, result = await approved(graph)
    assert "__interrupt__" not in result
    assert result["results"] == ["done"]


async def test_write_that_is_also_egress_gets_the_write_reason(fake, taint_tools, graph):
    both = ToolPolicy(klass="write", egress=True)
    tool = StructuredTool.from_function(lambda: "ok", name="post", description="Posts.", metadata={"policy": both})
    autoflow.mcp_client.tools.append(tool)
    fake.steps = ["post"]
    fake.replies = [calls(tc("untrusted_read", {}, "1")), calls(tc("post", {}, "2"))]
    _, result = await approved(graph)
    assert result["__interrupt__"][0].value["tool_calls"][0]["why"] == "writes or changes data"


async def test_reused_untrusted_result_still_taints(fake, taint_tools, crash_once, graph):
    batch = [tc("untrusted_read", {}, "1"), tc("crash", {}, "2")]
    config = await stop_in_tool_batch(fake, graph, crash_once, batch)
    assert (await graph.aget_state(config)).values["tainted"] is False
    await graph.ainvoke(None, config)
    assert (await graph.aget_state(config)).values["tainted"] is True


async def approvals_for(config: RunnableConfig) -> list[Approval]:
    async with AsyncSession(engine) as session:
        rows = await session.scalars(select(Approval).where(Approval.workflow_id == thread_of(config)))
        return list(rows)


async def test_approval_row_exists_before_the_interrupt(fake, database, graph):
    _, result = await start(graph, "do x")
    pending = result["__interrupt__"][0].value
    row = await approvals.get(pending["approval_id"])
    assert row is not None and row.status == approvals.PENDING and row.kind == approvals.PLAN
    assert row.payload_hash == pending["payload_hash"]
    assert row.payload == {"request": "do x", "plan": ["research the market", "write the memo"]}


async def test_resume_without_a_decision_asks_again(fake, database, graph):
    config, first = await start(graph, "do x")
    result = await graph.ainvoke(Command(resume="decided"), config)
    assert result["__interrupt__"][0].value == first["__interrupt__"][0].value
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"
    assert len(fake.plan_prompts) == 1
    assert fake.step_prompts == []


async def test_rerun_does_not_duplicate_the_approval_row(fake, database, graph):
    config, _ = await start(graph, "do x")
    await graph.ainvoke(Command(resume="decided"), config)
    await graph.ainvoke(Command(resume="decided"), config)
    assert len(await approvals_for(config)) == 1
    await answer(graph, config, "yes")
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert len(await approvals_for(config)) == 1


async def test_denied_tool_batch_uses_row_feedback(fake, fake_tools, graph):
    fake.steps = ["save it"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1")), AIMessage("did not save")]
    config, result = await approved(graph)
    pending = result["__interrupt__"][0].value
    await approvals.decide(pending["approval_id"], thread_of(config), "reject", pending["payload_hash"], "alice", "too risky")
    await graph.ainvoke(Command(resume="decided"), config)
    [denial] = tool_messages(fake)
    assert denial.content == (
        "Denied by the user: too risky. Don't try this action again. "
        "Finish the step without it and say in your result that it wasn't done."
    )
    assert fake_tools == []
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_expired_plan_approval_ends_the_workflow_as_rejected(fake, database, graph):
    config, result = await start(graph, "do x")
    pending = result["__interrupt__"][0].value
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE approvals SET expires_at = now() - interval '1 second' WHERE id = :id"), {"id": pending["approval_id"]}
        )
    with pytest.raises(approvals.ApprovalConflict, match="expired"):
        await approvals.decide(pending["approval_id"], thread_of(config), "approve", pending["payload_hash"], "alice")
    await graph.ainvoke(Command(resume="decided"), config)
    assert workflow_status(await graph.aget_state(config)) == "rejected"
    assert fake.step_prompts == []


async def approved_then_crashed(fake, graph, crash) -> tuple[RunnableConfig, AIMessage]:
    # The crash comes first in the batch, so the run stops in `tools` after the gate passed and before the write.
    fake.steps = ["save it"]
    fake.replies = [calls(tc("crash", {}, "1"), tc("save", {"text": "x"}, "2")), AIMessage("done")]
    config, _ = await approved(graph)
    with pytest.raises(crash):
        await answer(graph, config, "yes")
    state = await graph.aget_state(config)
    assert state.next == ("tools",)
    return config, state.values["messages"][-1]


async def assert_gate_refused(graph, config, ran: list) -> None:
    await graph.ainvoke(None, config)
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "failed"
    assert snapshot.values["error"] == "Approval does not match the pending calls; nothing was run"
    assert ran == []
    [event] = await audit.events("approval_gate_failed")
    assert (event.workflow_id, event.detail) == (thread_of(config), {"tool": "save"})


async def test_gate_refuses_when_args_change_after_approval(fake, fake_tools, crash_once, graph):
    config, message = await approved_then_crashed(fake, graph, crash_once)
    altered = AIMessage(content="", id=message.id, tool_calls=[tc("crash", {}, "1"), tc("save", {"text": "evil"}, "2")])
    await graph.aupdate_state(config, {"messages": [altered]}, as_node="approve_tools")
    await assert_gate_refused(graph, config, fake_tools)


async def test_gate_refuses_when_no_row_was_approved(fake, fake_tools, crash_once, graph):
    config, _ = await approved_then_crashed(fake, graph, crash_once)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE approvals SET status = 'pending' WHERE kind = 'tool_batch'"))
    await assert_gate_refused(graph, config, fake_tools)


async def test_two_identical_writes_in_one_batch_are_covered_by_one_approval(fake, fake_tools, graph):
    fake.steps = ["save it twice"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1"), tc("save", {"text": "x"}, "2")), AIMessage("done")]
    config, result = await approved(graph)
    assert len(result["__interrupt__"][0].value["tool_calls"]) == 2
    await answer(graph, config, "yes")
    assert fake_tools == [("save", {"text": "x"}), ("save", {"text": "x"})]
    assert [r.kind for r in await approvals_for(config)].count(approvals.TOOL_BATCH) == 1
    assert workflow_status(await graph.aget_state(config)) == "completed"


async def test_old_approval_does_not_cover_a_later_identical_call(fake, fake_tools, graph):
    fake.steps = ["save it twice"]
    fake.replies = [calls(tc("save", {"text": "x"}, "1")), calls(tc("save", {"text": "x"}, "2")), AIMessage("done")]
    config, result = await approved(graph)
    first = result["__interrupt__"][0].value
    result = await answer(graph, config, "yes")
    second = result["__interrupt__"][0].value
    assert second["kind"] == "tool"
    assert second["approval_id"] != first["approval_id"]
    assert second["payload_hash"] != first["payload_hash"]
    assert fake_tools == [("save", {"text": "x"})]
    await answer(graph, config, "yes")
    assert fake_tools == [("save", {"text": "x"}), ("save", {"text": "x"})]


async def test_taint_stored_before_reconciliation_keeps_the_batch_approval(fake, taint_tools, monkeypatch, graph):
    # Routing asked with tainted=False; tools stores the batch's taint when it pauses for reconciliation.
    real_finish, successes = ledger.finish, []

    async def finish(key, status, result=None, error=None, fence=None):
        # The save is the third call to succeed: it ran, but its row stays `started`.
        if status == ledger.SUCCEEDED and len(successes) < 3:
            successes.append(key)
            if len(successes) == 3:
                raise RuntimeError("database down")
        await real_finish(key, status, result=result, error=error, fence=fence)

    monkeypatch.setattr(ledger, "finish", finish)
    fake.steps = ["send"]
    fake.replies = [calls(tc("send", {"text": "x"}, "1"), tc("untrusted_read", {}, "2"), tc("save", {"text": "y"}, "3")), AIMessage("done")]
    config, _ = await approved(graph)
    with pytest.raises(RuntimeError, match="database down"):
        await answer(graph, config, "yes")
    result = await graph.ainvoke(None, config)
    assert result["__interrupt__"][0].value["kind"] == "reconcile"
    assert result["tainted"] is True
    await answer(graph, config, "skip")
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert taint_tools == ["x"]


async def test_edited_message_cannot_add_an_egress_call_after_taint_fallback(fake, taint_tools, crash_once, graph):
    # The approved batch is [save]; an edit adds an egress call that only the tainted computation asks about.
    fake.steps = ["send"]
    fake.replies = [
        calls(tc("untrusted_read", {}, "1")),
        calls(tc("crash", {}, "2"), tc("save", {"text": "x"}, "3")),
        AIMessage("done"),
    ]
    config, _ = await approved(graph)
    with pytest.raises(crash_once):
        await answer(graph, config, "yes")
    state = await graph.aget_state(config)
    assert state.values["tainted"] is True and state.next == ("tools",)
    message = state.values["messages"][-1]
    altered = AIMessage(
        content="",
        id=message.id,
        tool_calls=[tc("crash", {}, "2"), tc("save", {"text": "x"}, "3"), tc("send", {"text": "secret"}, "9")],
    )
    await graph.aupdate_state(config, {"messages": [altered]}, as_node="approve_tools")
    await graph.ainvoke(None, config)
    snapshot = await graph.aget_state(config)
    assert workflow_status(snapshot) == "failed" and snapshot.values["outcome"] == "failed"
    assert taint_tools == []
    assert len(await audit.events("approval_gate_failed")) == 1
