import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("crashing", log_level="WARNING")


@mcp.tool()
def echo(text: str) -> str:
    """Returns the text."""
    return text


@mcp.tool()
def die_read() -> str:
    """Kills the server process mid-call."""
    os._exit(1)


@mcp.tool()
def die_write() -> str:
    """Kills the server process mid-call (declared a write in the policy)."""
    os._exit(1)


if __name__ == "__main__":
    mcp.run()
