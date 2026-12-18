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


def count_notes() -> int:
    with engine.connect() as conn:
        return conn.execute(text("SELECT count(*) FROM notes")).scalar_one()


def test_empty_or_blank_key_is_treated_as_no_key():
    ids = {save_note("t", "b", idempotency_key=key)["id"] for key in ("", "", "  ", "  ", None)}
    assert len(ids) == 5
    assert count_notes() == 5


def test_same_key_saves_one_note():
    first = save_note("t", "b", idempotency_key="k1")
    again = save_note("t", "b", idempotency_key="k1")
    assert again == first
    assert count_notes() == 1
    assert save_note("t", "b", idempotency_key="k2")["id"] != first["id"]
    assert count_notes() == 2


def test_no_key_always_saves_a_new_note():
    assert save_note("t", "b")["id"] != save_note("t", "b")["id"]
    assert count_notes() == 2


def test_create_tables_upgrades_an_existing_notes_table():
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE notes DROP COLUMN idempotency_key"))
    create_tables()
    with engine.connect() as conn:
        found = conn.execute(text(
            "SELECT count(*) FROM information_schema.columns WHERE table_name = 'notes' AND column_name = 'idempotency_key'"
        )).scalar_one()
        index = conn.execute(
            text("SELECT count(*) FROM pg_indexes WHERE tablename = 'notes' AND indexname = 'notes_idempotency_key_idx'")
        ).scalar_one()
    assert found == 1
    assert index == 1
    assert save_note("t", "b", idempotency_key="k")["id"] == save_note("t", "b", idempotency_key="k")["id"]
