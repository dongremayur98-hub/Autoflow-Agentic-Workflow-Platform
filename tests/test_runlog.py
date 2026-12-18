import logging

import pytest
from sqlalchemy import text

from autoflow import runlog
from autoflow.db import engine
from autoflow.observability import bind

pytestmark = pytest.mark.anyio

KEY = "gsk_supersecretvalue123"


@pytest.fixture(autouse=True)
async def empty_events(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE run_events"))


async def test_record_then_events_round_trip_with_bound_context():
    with bind(workflow_id="w1", run_attempt=2):
        await runlog.record("node", "plan", duration_ms=12, model="m")
    (event,) = await runlog.events("w1")
    assert (event.kind, event.name, event.status, event.duration_ms) == ("node", "plan", "ok", 12)
    assert event.run_attempt == 2
    assert event.detail == {"model": "m"}
    assert event.ts is not None


async def test_record_redacts_secrets_in_detail(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    await runlog.record("tool", "t", workflow_id="w1", note=f"failed with {KEY}", nested=1)
    (event,) = await runlog.events("w1")
    assert KEY not in str(event.detail)
    assert event.detail["nested"] == 1


async def test_record_strips_nul():
    await runlog.record("tool", "t", workflow_id="w1", note="a\x00b")
    (event,) = await runlog.events("w1")
    assert event.detail["note"] == "ab"


async def test_record_never_raises_when_the_insert_fails(monkeypatch, caplog):
    def broken():
        raise RuntimeError("password=hunter2-leaks")

    monkeypatch.setattr(runlog, "session", broken)
    with caplog.at_level(logging.WARNING, logger="autoflow.runlog"):
        await runlog.record("node", "plan", workflow_id="w1")
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "hunter2" not in caplog.text


async def test_events_pagination_and_order():
    for n in range(5):
        await runlog.record("node", f"n{n}", workflow_id="w1")
    await runlog.record("node", "other", workflow_id="w2")
    names = [e.name for e in await runlog.events("w1", limit=2, offset=1)]
    assert names == ["n1", "n2"]
