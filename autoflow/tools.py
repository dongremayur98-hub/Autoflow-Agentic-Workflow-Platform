from langchain_core.tools import BaseTool

from autoflow import mcp_client
from autoflow.policy import ToolPolicy


def is_read_only(tool: BaseTool) -> bool:
    # MCP annotations are hints a server opts into; anything not marked read-only is treated as a side effect.
    return bool((tool.metadata or {}).get("readOnlyHint"))


def policy_of(tool: BaseTool) -> ToolPolicy | None:
    return (tool.metadata or {}).get("policy")


def is_untrusted(tool: BaseTool) -> bool:
    policy = policy_of(tool)
    return policy is not None and policy.untrusted


def is_egress(tool: BaseTool) -> bool:
    policy = policy_of(tool)
    return policy is not None and policy.egress


def find_tool(name: str) -> BaseTool | None:
    return next((t for t in mcp_client.tools if t.name == name), None)


def is_safe_to_repeat(tool: BaseTool) -> bool:
    # A read changes nothing; a write is safe only if its server dedupes on the idempotency key we send.
    return is_read_only(tool) or tool.name in mcp_client.idempotent
