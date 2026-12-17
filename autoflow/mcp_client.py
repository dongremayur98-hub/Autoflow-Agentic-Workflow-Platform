import json
import os
import re
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from langchain_mcp_adapters.tools import load_mcp_tools

from autoflow import audit
from autoflow.policy import PolicyError, ToolPolicy, parse_server_policy, schema_hash

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "mcp_servers.json"

tools: list[BaseTool] = []
stack: AsyncExitStack | None = None
idempotent: set[str] = set()


class ToolServerError(Exception):
    def __init__(self, name: str, cause: object):
        super().__init__(f"MCP server '{name}' failed to start: {cause}")


def load_connections(
    path: Path = CONFIG_PATH,
) -> tuple[dict[str, Connection], set[str], dict[str, dict[str, ToolPolicy]]]:
    connections: dict[str, Any] = json.loads(path.read_text())
    always_ask = set()
    policies: dict[str, dict[str, ToolPolicy]] = {}
    for name, config in connections.items():
        approval = config.pop("approval", "annotations")
        if approval not in ("annotations", "always"):
            raise ToolServerError(name, f"unknown approval policy {approval!r}")
        if approval == "always":
            always_ask.add(name)
        try:
            policies[name] = parse_server_policy(config.pop("policy", None))
        except PolicyError as e:
            raise ToolServerError(name, e) from e
        # Servers get only the env vars listed for them, so secrets like GROQ_API_KEY never reach third-party servers.
        config["env"] = {key: os.path.expandvars(value) for key, value in config.get("env", {}).items()}
        for value in config["env"].values():
            if missing := re.search(r"\$\{(\w+)\}", value):
                raise ToolServerError(name, f"environment variable {missing.group(1)} is not set")
        config.setdefault("cwd", str(ROOT))
    return connections, always_ask, policies


def first_error(e: BaseException) -> BaseException:
    while isinstance(e, BaseExceptionGroup):
        e = e.exceptions[0]
    return e


def hide_idempotency_key(tool: BaseTool) -> None:
    schema = tool.args_schema
    if not isinstance(schema, dict) or "idempotency_key" not in schema.get("properties", {}):
        return
    idempotent.add(tool.name)
    # The key comes from the ledger, so the LLM must never see or fill it.
    tool.args_schema = {
        **schema,
        "properties": {k: v for k, v in schema["properties"].items() if k != "idempotency_key"},
        "required": [k for k in schema.get("required", []) if k != "idempotency_key"],
    }


async def connect_tools(path: Path = CONFIG_PATH, enforce_pins: bool = True) -> None:
    global stack
    connections, always_ask, policies = load_connections(path)
    client = MultiServerMCPClient(connections)
    stack = AsyncExitStack()
    for name in connections:
        try:
            session = await stack.enter_async_context(client.session(name))
            offered = await load_mcp_tools(session, server_name=name)
            # Default deny: a tool the policy doesn't list is never loaded, so the model can't see it.
            loaded = []
            for tool in offered:
                if tool.name not in policies[name]:
                    continue
                policy = policies[name][tool.name]
                # Hash before hide_idempotency_key edits the schema, so the pin matches what the server sent.
                actual = schema_hash(tool)
                if enforce_pins and policy.sha256 is not None and policy.sha256 != actual:
                    await audit.record("tool_pin_mismatch", tool=tool.name, expected=policy.sha256, actual=actual)
                    continue
                tool.metadata = {**(tool.metadata or {}), "server": name, "schema_hash": actual}
                loaded.append(tool)
            for tool in loaded:
                policy = policies[name][tool.name]
                schema = tool.args_schema if isinstance(tool.args_schema, dict) else {}
                # A rule on a misspelt argument (uri for url) would silently switch its check off.
                if unknown := sorted(set(policy.args) - set(schema.get("properties", {}))):
                    raise ToolServerError(name, f"policy for '{tool.name}' names unknown argument '{unknown[0]}'")
                metadata = tool.metadata or {}
                # The class is our decision; an annotation can only make it stricter.
                read = policy.klass == "read" and not metadata.get("destructiveHint")
                tool.metadata = {**metadata, "policy": policy, "readOnlyHint": read and name not in always_ask}
                if read and name in always_ask:
                    tool.metadata["always_ask"] = True
                hide_idempotency_key(tool)
            for tool in loaded:
                if any(t.name == tool.name for t in tools):
                    raise ToolServerError(name, f"duplicate tool name '{tool.name}'")
            tools.extend(loaded)
        except ToolServerError:
            await close_tools()
            raise
        except Exception as e:
            await close_tools()
            raise ToolServerError(name, first_error(e)) from e


async def close_tools() -> None:
    global stack
    if stack is not None:
        await stack.aclose()
        stack = None
    tools.clear()
    idempotent.clear()
