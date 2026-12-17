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

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "mcp_servers.json"

tools: list[BaseTool] = []
stack: AsyncExitStack | None = None


class ToolServerError(Exception):
    def __init__(self, name: str, cause: object):
        super().__init__(f"MCP server '{name}' failed to start: {cause}")


def load_connections(path: Path = CONFIG_PATH) -> dict[str, Connection]:
    connections: dict[str, Any] = json.loads(path.read_text())
    for name, config in connections.items():
        # Servers get only the env vars listed for them, so secrets like GROQ_API_KEY never reach third-party servers.
        config["env"] = {key: os.path.expandvars(value) for key, value in config.get("env", {}).items()}
        for value in config["env"].values():
            if missing := re.search(r"\$\{(\w+)\}", value):
                raise ToolServerError(name, f"environment variable {missing.group(1)} is not set")
        config.setdefault("cwd", str(ROOT))
    return connections


def first_error(e: BaseException) -> BaseException:
    while isinstance(e, BaseExceptionGroup):
        e = e.exceptions[0]
    return e


async def connect_tools(path: Path = CONFIG_PATH) -> None:
    global stack
    connections = load_connections(path)
    client = MultiServerMCPClient(connections)
    stack = AsyncExitStack()
    for name in connections:
        try:
            session = await stack.enter_async_context(client.session(name))
            tools.extend(await load_mcp_tools(session, server_name=name))
        except Exception as e:
            await close_tools()
            raise ToolServerError(name, first_error(e)) from e


async def close_tools() -> None:
    global stack
    if stack is not None:
        await stack.aclose()
        stack = None
    tools.clear()
