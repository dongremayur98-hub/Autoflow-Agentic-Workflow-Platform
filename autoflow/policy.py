from dataclasses import dataclass, field
from typing import Literal, cast

from autoflow.config import TOOL_MAX_OUTPUT_BYTES

CLASSES = ("read", "write", "destructive")
TOOL_KEYS = {"class", "timeout_s", "max_output_bytes", "untrusted", "egress", "args", "sha256"}
ARG_KEYS = {"schemes", "block_private"}


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class ArgRule:
    schemes: tuple[str, ...] = ()
    block_private: bool = False


@dataclass(frozen=True)
class ToolPolicy:
    klass: Literal["read", "write", "destructive"]
    timeout_s: float | None = None
    max_output_bytes: int = TOOL_MAX_OUTPUT_BYTES
    untrusted: bool = False
    egress: bool = False
    args: dict[str, ArgRule] = field(default_factory=dict)
    sha256: str | None = None


def parse_arg_rule(tool: str, arg: str, raw: object) -> ArgRule:
    if not isinstance(raw, dict):
        raise PolicyError(f"{tool}.{arg}: rule must be an object")
    if unknown := set(raw) - ARG_KEYS:
        raise PolicyError(f"{tool}.{arg}: unknown key {sorted(unknown)[0]!r}")
    return ArgRule(schemes=tuple(raw.get("schemes", ())), block_private=bool(raw.get("block_private", False)))


def parse_tool_policy(name: str, raw: object) -> ToolPolicy:
    if not isinstance(raw, dict):
        raise PolicyError(f"{name}: policy must be an object")
    if unknown := set(raw) - TOOL_KEYS:
        raise PolicyError(f"{name}: unknown key {sorted(unknown)[0]!r}")
    klass = raw.get("class")
    if klass not in CLASSES:
        raise PolicyError(f"{name}: unknown class {klass!r}")
    extra = {k: v for k, v in raw.items() if k in ("timeout_s", "max_output_bytes", "untrusted", "egress", "sha256")}
    args = {arg: parse_arg_rule(name, arg, rule) for arg, rule in raw.get("args", {}).items()}
    return ToolPolicy(klass=cast(Literal["read", "write", "destructive"], klass), args=args, **extra)


def parse_server_policy(raw: object) -> dict[str, ToolPolicy]:
    if not isinstance(raw, dict):
        raise PolicyError("no policy; unlisted tools are denied, so the server needs a policy")
    if unknown := set(raw) - {"tools"}:
        raise PolicyError(f"unknown key {sorted(unknown)[0]!r}")
    tools = raw.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise PolicyError("policy lists no tools")
    return {name: parse_tool_policy(name, entry) for name, entry in tools.items()}
