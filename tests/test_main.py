from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import main
from autoflow.graph import builder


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


def test_ctrl_c_at_approval_says_saved(fake, monkeypatch, capsys):
    answers(monkeypatch, KeyboardInterrupt)
    workflow_id = uuid4().hex
    main.drive(workflow_id, request="do x")
    assert f"Saved. Continue with: uv run python main.py open {workflow_id}" in capsys.readouterr().out


def test_ctrl_c_mid_execution_says_stopped(fake, monkeypatch, capsys):
    fake.fail_on_step = KeyboardInterrupt
    answers(monkeypatch, "yes")
    main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "Workflow stopped." in out
    assert "Saved." not in out


def test_llm_error_mid_execution_reports_without_traceback(fake, monkeypatch, capsys):
    fake.fail_on_step = RuntimeError
    answers(monkeypatch, "yes")
    main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "LLM unavailable" in out
    assert "Workflow stopped." in out


def test_approve_prints_results(fake, monkeypatch, capsys):
    answers(monkeypatch, "yes")
    main.drive(uuid4().hex, request="do x")
    out = capsys.readouterr().out
    assert "## research the market\nresult 1" in out
    assert "## write the memo\nresult 2" in out
