import asyncio
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import main
from autoflow.db import SchemaOutOfDate
from autoflow.graph import builder
from autoflow.mcp_client import ToolServerError

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def memory_graph(monkeypatch):
    monkeypatch.setattr(main, "graph", builder.compile(checkpointer=InMemorySaver()))


def answers(monkeypatch, *replies: str | type[BaseException]) -> list[str]:
    queue = list(replies)
    prompts: list[str] = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        reply = queue.pop(0)
        if isinstance(reply, str):
            return reply
        raise reply()

    monkeypatch.setattr("builtins.input", fake_input)
    return prompts


async def test_ctrl_c_at_approval_says_saved(fake, monkeypatch, capsys):
    answers(monkeypatch, KeyboardInterrupt)
    workflow_id = uuid4().hex
    await main.drive(workflow_id, request="do x")
    assert f"Saved. Continue with: uv run python main.py open {workflow_id}" in capsys.readouterr().out


@pytest.mark.xfail(reason="approvals are decided through the approvals table; rewritten in Task 11", strict=False)
async def test_ctrl_c_mid_execution_says_stopped(fake, monkeypatch, capsys):
    started = asyncio.Event()

    async def hang(prompt):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(fake, "ainvoke", hang)
    answers(monkeypatch, "yes")
    # asyncio.run turns Ctrl-C into cancelling the main task; this does the same.
    task = asyncio.create_task(main.drive(uuid4().hex, request="do x"))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    await task
    out = capsys.readouterr().out
    assert "Workflow stopped." in out
    assert "Saved." not in out


@pytest.mark.xfail(reason="approvals are decided through the approvals table; rewritten in Task 11", strict=False)
async def test_llm_error_mid_execution_reports_without_traceback(fake, monkeypatch, capsys):
    fake.fail_on_step = RuntimeError
    answers(monkeypatch, "yes")
    await main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "LLM unavailable" in out
    assert "Workflow stopped." in out


async def test_stopped_workflow_prints_the_resume_command(fake, monkeypatch, capsys):
    fake.fail_on_step = RuntimeError
    answers(monkeypatch, "yes")
    workflow_id = uuid4().hex
    await main.drive(workflow_id, request="do x")
    assert f"uv run python main.py open {workflow_id}" in capsys.readouterr().out


@pytest.mark.xfail(reason="approvals are decided through the approvals table; rewritten in Task 11", strict=False)
async def test_open_stopped_workflow_resumes_and_prints_results(fake, monkeypatch, capsys):
    fake.fail_on_step = RuntimeError
    answers(monkeypatch, "yes", "yes")  # approve the plan, then confirm the resume
    workflow_id = uuid4().hex
    await main.drive(workflow_id, request="do x")
    capsys.readouterr()
    fake.fail_on_step = None
    await main.open_workflow(workflow_id)
    out = capsys.readouterr().out
    assert "## research the market\nresult 1" in out
    assert "## write the memo\nresult 2" in out


async def test_declining_the_resume_prompt_leaves_the_workflow_stopped(fake, monkeypatch, capsys):
    fake.fail_on_step = RuntimeError
    answers(monkeypatch, "yes", "no")
    workflow_id = uuid4().hex
    await main.drive(workflow_id, request="do x")
    capsys.readouterr()
    fake.fail_on_step = None
    calls_before = len(fake.step_prompts)
    await main.open_workflow(workflow_id)
    assert len(fake.step_prompts) == calls_before
    assert f"main.py open {workflow_id}" in capsys.readouterr().out


@pytest.mark.xfail(reason="approvals are decided through the approvals table; rewritten in Task 11", strict=False)
async def test_open_after_an_interrupted_write_asks_how_it_ended(fake, ledger_tools, finish_fails_once, monkeypatch, capsys):
    fake.steps = ["save it"]
    save_call = {"name": "save", "args": {"text": "x"}, "id": "1", "type": "tool_call"}
    fake.replies = [AIMessage("", tool_calls=[save_call]), AIMessage("done")]
    workflow_id = uuid4().hex
    answers(monkeypatch, "yes", "yes")  # approve the plan and the write; recording its result then fails
    await main.drive(workflow_id, request="do x")
    assert "database down" in capsys.readouterr().out

    prompts = answers(monkeypatch, "yes", "maybe", "skip")  # confirm the resume; a bad answer asks again
    await main.open_workflow(workflow_id)
    out = capsys.readouterr().out
    assert out.count('  save({"text": "x"})') == 2
    assert ["retry / skip / done <what the result was>" in p for p in prompts] == [False, True, True]
    assert "## save it\ndone" in out
    assert ledger_tools.calls == [("save", {"text": "x"})]


async def test_needs_reconciliation_says_saved(fake, ledger_tools, finish_fails_once, monkeypatch, capsys):
    fake.steps = ["save it"]
    save_call = {"name": "save", "args": {"text": "x"}, "id": "1", "type": "tool_call"}
    fake.replies = [AIMessage("", tool_calls=[save_call]), AIMessage("done")]
    workflow_id = uuid4().hex
    answers(monkeypatch, "yes", "yes")
    await main.drive(workflow_id, request="do x")
    answers(monkeypatch, "yes", KeyboardInterrupt)
    await main.open_workflow(workflow_id)
    assert f"Saved. Continue with: uv run python main.py open {workflow_id}" in capsys.readouterr().out


async def test_open_completed_workflow_does_not_run_the_graph(fake, monkeypatch, capsys):
    answers(monkeypatch, "yes")
    workflow_id = uuid4().hex
    await main.drive(workflow_id, request="do x")
    runs = []
    original = main.graph.ainvoke

    async def spy(*args, **kwargs):
        runs.append(args)
        return await original(*args, **kwargs)

    monkeypatch.setattr(main.graph, "ainvoke", spy)
    await main.open_workflow(workflow_id)
    assert runs == []


@pytest.mark.xfail(reason="approvals are decided through the approvals table; rewritten in Task 11", strict=False)
async def test_approve_prints_results(fake, monkeypatch, capsys):
    answers(monkeypatch, "yes")
    await main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "## research the market\nresult 1" in out
    assert "## write the memo\nresult 2" in out


async def test_ask_passes_input_errors_through_even_if_the_loop_is_slow(monkeypatch):
    def fail(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", fail)
    task = asyncio.create_task(main.ask("> "))
    await asyncio.sleep(0)
    # Hold the loop so the reader thread finishes its except block before the loop runs its callback.
    time.sleep(0.2)
    with pytest.raises(EOFError):
        await asyncio.wait_for(task, 2)


@pytest.mark.xfail(reason="approvals are decided through the approvals table; rewritten in Task 11", strict=False)
async def test_tool_approval_is_shown_and_answered(fake, fake_tools, monkeypatch, capsys):
    fake.steps = ["save it"]
    save_call = {"name": "save", "args": {"text": "x"}, "id": "1", "type": "tool_call"}
    fake.replies = [AIMessage("", tool_calls=[save_call]), AIMessage("saved")]
    answers(monkeypatch, "yes", "yes")
    await main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "The workflow wants to run:" in out
    assert '  save({"text": "x"})' in out
    assert "## save it\nsaved" in out


async def test_failed_workflow_prints_the_reason(fake, monkeypatch, capsys):
    fake.steps = []
    answers(monkeypatch)
    await main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "Workflow failed: The plan is empty" in out


async def test_out_of_date_schema_prints_the_message_and_exits_1(monkeypatch, capsys):
    async def outdated(*args):
        raise SchemaOutOfDate("Database schema is out of date. Run: uv run alembic upgrade head")

    async def nothing(*args):
        pass

    monkeypatch.setattr(main, "init_db", outdated)
    monkeypatch.setattr(main, "close_db", nothing)
    monkeypatch.setattr(main, "close_tools", nothing)
    assert await main.run([]) == 1
    assert capsys.readouterr().out.strip() == "Database schema is out of date. Run: uv run alembic upgrade head"


async def test_unstartable_mcp_server_prints_one_line(monkeypatch, capsys):
    async def nothing(*args):
        pass

    async def broken():
        raise ToolServerError("broken", "boom")

    # The session-wide pool must stay open, so the database calls are stubbed out here.
    monkeypatch.setattr(main, "init_db", nothing)
    monkeypatch.setattr(main, "close_db", nothing)
    monkeypatch.setattr(main, "connect_tools", broken)
    assert await main.run([]) == 1
    out = capsys.readouterr().out
    assert out.strip() == "Can't start an MCP server: MCP server 'broken' failed to start: boom"


async def test_ctrl_c_at_first_prompt_still_closes_cleanly(monkeypatch, capsys):
    cancelling_at_cleanup = []

    async def nothing(*args):
        pass

    async def record_close_tools():
        # anyio task groups inside the real close_tools re-cancel a task that is still marked as cancelling.
        task = asyncio.current_task()
        cancelling_at_cleanup.append(task.cancelling() if task else None)

    started = asyncio.Event()

    async def hang(prompt):
        started.set()
        await asyncio.Event().wait()

    for name, stub in [("init_db", nothing), ("close_db", nothing), ("connect_tools", nothing),
                       ("close_tools", record_close_tools), ("ask", hang)]:
        monkeypatch.setattr(main, name, stub)
    task = asyncio.create_task(main.run([]))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    assert await task == 0
    assert cancelling_at_cleanup == [0]
    assert "Cancelled." in capsys.readouterr().out
