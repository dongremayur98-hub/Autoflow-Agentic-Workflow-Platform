import pytest
from mcp.server.fastmcp.exceptions import ToolError
from sqlalchemy import text

from mcp_servers.notes_server import create_tables, delete_note, engine, read_note, save_note, search_notes


@pytest.fixture(autouse=True)
def empty_notes():
    create_tables()
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE notes RESTART IDENTITY"))


def test_save_then_read():
    note_id = save_note("Acme", "Met their CTO")["id"]
    assert read_note(note_id)["body"] == "Met their CTO"


def test_search_matches_title_or_body_case_insensitive():
    save_note("Acme", "pricing call")
    save_note("Globex", "ACME competitor")
    save_note("Initech", "unrelated")
    assert {n["title"] for n in search_notes("acme")} == {"Acme", "Globex"}


def test_empty_search_lists_newest_first():
    save_note("first", "a")
    save_note("second", "b")
    assert [n["title"] for n in search_notes()] == ["second", "first"]


def test_read_or_delete_unknown_id_raises_tool_error():
    with pytest.raises(ToolError, match="No note with id 999"):
        read_note(999)
    with pytest.raises(ToolError, match="No note with id 999"):
        delete_note(999)
