import asyncio
import time
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import main
from autoflow.graph import builder

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def memory_graph(monkeypatch):
    monkeypatch.setattr(main, "graph", builder.compile(checkpointer=InMemorySaver()))


def answers(monkeypatch, *replies: str | type[BaseException]):
    queue = list(replies)

    def fake_input(prompt=""):
        reply = queue.pop(0)
        if isinstance(reply, str):
            return reply
        raise reply()

    monkeypatch.setattr("builtins.input", fake_input)


async def test_ctrl_c_at_approval_says_saved(fake, monkeypatch, capsys):
    answers(monkeypatch, KeyboardInterrupt)
    workflow_id = uuid4().hex
    await main.drive(workflow_id, request="do x")
    assert f"Saved. Continue with: uv run python main.py open {workflow_id}" in capsys.readouterr().out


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


async def test_llm_error_mid_execution_reports_without_traceback(fake, monkeypatch, capsys):
    fake.fail_on_step = RuntimeError
    answers(monkeypatch, "yes")
    await main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "LLM unavailable" in out
    assert "Workflow stopped." in out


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
