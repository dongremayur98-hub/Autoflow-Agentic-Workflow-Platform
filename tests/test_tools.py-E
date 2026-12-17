import json
from uuid import uuid4

import pytest
from langchain_core.tools import StructuredTool
from sqlalchemy import text

from autoflow import execution, mcp_client
from autoflow.db import engine
from autoflow.mcp_client import ToolServerError, close_tools, connect_tools
from autoflow.tools import find_tool, is_read_only

pytestmark = pytest.mark.anyio


@pytest.fixture
async def notes_config(tmp_path, database):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({
        "notes": {
            "transport": "stdio",
            "command": "uv",
            "args": ["run", "python", "mcp_servers/notes_server.py"],
            "env": {"DATABASE_URL": "${DATABASE_URL}"},
            "policy": {"tools": {
                "search_notes": {"class": "read"},
                "read_note": {"class": "read"},
                "save_note": {"class": "write"},
                "delete_note": {"class": "destructive"},
            }},
        }
    }))
    yield path
    await close_tools()


async def test_connect_loads_notes_tools_with_read_only_flags(notes_config):
    await connect_tools(notes_config)
    flags = {t.name: is_read_only(t) for t in mcp_client.tools}
    assert flags == {"search_notes": True, "read_note": True, "save_note": False, "delete_note": False}


async def test_saved_note_lands_in_the_test_database(notes_config):
    await connect_tools(notes_config)
    save = find_tool("save_note")
    assert save is not None
    title = uuid4().hex
    await save.ainvoke({"title": title, "body": "b"})
    async with engine.connect() as conn:
        count = (await conn.execute(text("SELECT count(*) FROM notes WHERE title = :t"), {"t": title})).scalar()
    assert count == 1


def test_tool_without_annotations_is_not_read_only():
    bare = StructuredTool.from_function(lambda: "x", name="bare", description="d")
    assert is_read_only(bare) is False


async def test_server_that_cannot_start_names_itself(tmp_path):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"broken": {"transport": "stdio", "command": "definitely-not-a-command", "args": []}}))
    with pytest.raises(ToolServerError, match="MCP server 'broken' failed to start"):
        await connect_tools(path)
    assert mcp_client.tools == []


async def test_missing_env_var_names_server_and_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"notes": {"transport": "stdio", "command": "uv", "args": [], "env": {"X": "${NOT_SET_ANYWHERE}"},
                                           "policy": {"tools": {"t": {"class": "read"}}}}}))
    with pytest.raises(ToolServerError, match="MCP server 'notes' failed to start: environment variable NOT_SET_ANYWHERE is not set"):
        await connect_tools(path)


async def test_approval_always_stops_trusting_a_servers_annotations(notes_config):
    config = json.loads(notes_config.read_text())
    config["notes"]["approval"] = "always"
    notes_config.write_text(json.dumps(config))
    await connect_tools(notes_config)
    assert {t.name: is_read_only(t) for t in mcp_client.tools} == {
        "search_notes": False, "read_note": False, "save_note": False, "delete_note": False,
    }


async def test_unknown_approval_policy_names_the_server(tmp_path):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"notes": {"transport": "stdio", "command": "uv", "args": [], "approval": "sometimes"}}))
    with pytest.raises(ToolServerError, match="MCP server 'notes' failed to start: unknown approval policy 'sometimes'"):
        await connect_tools(path)


async def test_server_side_tool_error_comes_back_as_an_error_message(notes_config):
    await connect_tools(notes_config)
    read = find_tool("read_note")
    assert read is not None
    reply = await read.ainvoke({"type": "tool_call", "name": "read_note", "args": {"note_id": 999999}, "id": "c1"})
    assert reply.status == "error"
    assert "No note with id 999999" in str(reply.content)


async def test_connect_hides_the_idempotency_key_from_the_llm(notes_config):
    await connect_tools(notes_config)
    save = find_tool("save_note")
    assert save is not None
    assert "save_note" in mcp_client.idempotent
    assert "read_note" not in mcp_client.idempotent
    assert isinstance(save.args_schema, dict)
    assert "idempotency_key" not in save.args_schema["properties"]
    assert "idempotency_key" not in save.args_schema.get("required", [])


async def test_same_key_through_the_real_server_saves_once(notes_config):
    await connect_tools(notes_config)
    save = find_tool("save_note")
    assert save is not None
    title = uuid4().hex
    call = {"type": "tool_call", "name": "save_note", "args": {"title": title, "body": "b"}, "id": "c1"}
    key = uuid4().hex
    first = await execution.execute_call(save, call, key, safe=False)  # type: ignore[arg-type]
    again = await execution.execute_call(save, call, key, safe=False)  # type: ignore[arg-type]
    assert execution.text_of(first.message.content) == execution.text_of(again.message.content)
    async with engine.connect() as conn:
        count = (await conn.execute(text("SELECT count(*) FROM notes WHERE title = :t"), {"t": title})).scalar()
    assert count == 1


def with_policy(path, tools):
    config = json.loads(path.read_text())
    config["notes"]["policy"] = {"tools": tools} if tools is not None else None
    if tools is None:
        del config["notes"]["policy"]
    path.write_text(json.dumps(config))


async def test_unlisted_tool_is_not_loaded(notes_config):
    with_policy(notes_config, {"search_notes": {"class": "read"}})
    await connect_tools(notes_config)
    assert [t.name for t in mcp_client.tools] == ["search_notes"]


async def test_policy_class_overrides_read_only_hint(notes_config):
    with_policy(notes_config, {"search_notes": {"class": "write"}})
    await connect_tools(notes_config)
    assert is_read_only(mcp_client.tools[0]) is False


async def test_destructive_annotation_tightens(notes_config):
    with_policy(notes_config, {"delete_note": {"class": "read"}})
    await connect_tools(notes_config)
    assert is_read_only(mcp_client.tools[0]) is False


async def test_server_without_policy_fails_to_start(notes_config):
    with_policy(notes_config, None)
    with pytest.raises(ToolServerError, match="'notes'.*no policy"):
        await connect_tools(notes_config)
    assert mcp_client.tools == []


async def test_duplicate_tool_names_fail(notes_config):
    config = json.loads(notes_config.read_text())
    config["notes2"] = config["notes"]
    notes_config.write_text(json.dumps(config))
    with pytest.raises(ToolServerError, match="'notes2'.*duplicate tool name"):
        await connect_tools(notes_config)
    assert mcp_client.tools == []


def pin_notes(path, pins):
    config = json.loads(path.read_text())
    for name, digest in pins.items():
        config["notes"]["policy"]["tools"][name]["sha256"] = digest
    path.write_text(json.dumps(config))


async def test_pin_mismatch_drops_tool_and_audits(notes_config):
    from autoflow import audit
    pin_notes(notes_config, {"read_note": "0" * 64})
    await connect_tools(notes_config)
    names = {t.name for t in mcp_client.tools}
    assert "read_note" not in names and "search_notes" in names
    events = [e for e in await audit.events("tool_pin_mismatch") if e.detail["tool"] == "read_note"]
    assert events and events[-1].detail["expected"] == "0" * 64 and len(events[-1].detail["actual"]) == 64


async def test_matching_pin_loads_tool(notes_config):
    await connect_tools(notes_config, enforce_pins=False)
    hashes = {t.name: (t.metadata or {})["schema_hash"] for t in mcp_client.tools}
    await close_tools()
    pin_notes(notes_config, hashes)
    await connect_tools(notes_config)
    assert {t.name for t in mcp_client.tools} == set(hashes)
    assert hashes["save_note"] == hashes["save_note"] and len(hashes) == 4


async def test_arg_rule_for_an_argument_the_tool_lacks_fails(notes_config):
    # A typo here would silently switch the URL check off.
    with_policy(notes_config, {"search_notes": {"class": "read", "args": {"uri": {"schemes": ["https"]}}}})
    with pytest.raises(ToolServerError, match="'notes'.*search_notes.*'uri'"):
        await connect_tools(notes_config)
    assert mcp_client.tools == []


async def test_arg_rule_for_a_real_argument_loads(notes_config):
    with_policy(notes_config, {"search_notes": {"class": "read", "args": {"query": {"schemes": ["https"]}}}})
    await connect_tools(notes_config)
    assert [t.name for t in mcp_client.tools] == ["search_notes"]


async def test_arg_rule_on_a_tool_the_server_lacks_is_ignored(notes_config):
    with_policy(notes_config, {"search_notes": {"class": "read"}, "nope": {"class": "read", "args": {"x": {}}}})
    await connect_tools(notes_config)
    assert [t.name for t in mcp_client.tools] == ["search_notes"]


async def test_always_ask_read_tool_gives_a_truthful_reason(notes_config):
    from langchain_core.messages import AIMessage

    from autoflow.nodes import ALWAYS_ASK_REASON, WRITE_REASON, approval_reasons

    config = json.loads(notes_config.read_text())
    config["notes"]["approval"] = "always"
    notes_config.write_text(json.dumps(config))
    await connect_tools(notes_config)
    message = AIMessage("", tool_calls=[
        {"name": "search_notes", "args": {"query": "a"}, "id": "1", "type": "tool_call"},
        {"name": "save_note", "args": {"title": "t", "body": "b"}, "id": "2", "type": "tool_call"},
        {"name": "delete_note", "args": {"note_id": 1}, "id": "3", "type": "tool_call"},
    ])
    assert [why for _, why in approval_reasons(message, False)] == [ALWAYS_ASK_REASON, WRITE_REASON, WRITE_REASON]
    assert ALWAYS_ASK_REASON == "this server is configured to always ask"
