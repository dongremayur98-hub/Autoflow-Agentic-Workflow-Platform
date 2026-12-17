import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from autoflow import audit
from autoflow.db import engine

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def clean(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE audit_events"))


async def test_record_and_read_back():
    await audit.record("login", workflow_id="w1", actor="alice", ip="1.2.3.4")
    await audit.record("other", workflow_id="w2")
    [row] = await audit.events(kind="login")
    assert (row.kind, row.workflow_id, row.actor) == ("login", "w1", "alice")
    assert row.detail == {"ip": "1.2.3.4"}
    assert [e.kind for e in await audit.events()] == ["login", "other"]
    assert [e.kind for e in await audit.events(workflow_id="w2")] == ["other"]


async def test_audit_rows_cannot_be_updated():
    await audit.record("login")
    with pytest.raises(DBAPIError, match="append-only"):
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE audit_events SET kind='x'"))


async def test_audit_rows_cannot_be_deleted():
    await audit.record("login")
    with pytest.raises(DBAPIError, match="append-only"):
        async with engine.begin() as conn:
            await conn.execute(text("DELETE FROM audit_events"))


async def test_detail_with_nul_is_stored():
    await audit.record("login", note="a\x00b")
    [row] = await audit.events()
    assert row.detail == {"note": "ab"}


@pytest.mark.parametrize(
    "value, label",
    [
        ("save_note", "save_note"),
        ("a.b-c_1", "a.b-c_1"),
        ("rm -rf /; <script>\n", "rm-rfscript"),
        ("x" * 100, "x" * 64),
        ("", ""),
    ],
)
async def test_safe_label_keeps_only_plain_characters(value, label):
    assert audit.safe_label(value) == label
