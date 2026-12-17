import asyncio
import ipaddress
import socket
from dataclasses import dataclass, field
from typing import Literal, cast
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator
from langchain_core.tools import BaseTool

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


NAT64 = ipaddress.ip_network("64:ff9b::/96")


async def resolve(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def is_private(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    # Allowlist: only globally routable addresses pass (the denylist missed CGNAT 100.64/10 and NAT64).
    return not ip.is_global or ip.is_loopback or ip.is_multicast or ip.is_unspecified


async def check_url(arg: str, value: object, rule: ArgRule) -> str | None:
    if not isinstance(value, str):
        return f"{arg} must be a string"
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:
        return f"{arg} is not a valid URL"
    if rule.schemes and parts.scheme not in rule.schemes:
        return f"{arg} scheme {parts.scheme!r} is not allowed"
    if "@" in parts.netloc:
        return f"{arg} must not contain credentials"
    if not host:
        return f"{arg} has no host"
    if not rule.block_private:
        return None
    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        try:
            addresses = await resolve(host)
        except (OSError, UnicodeError):
            return f"{arg} host could not be resolved"
    if not addresses or any(is_private(a) for a in addresses):
        return f"{arg} points to a private or reserved address"
    return None


async def check_call(tool: BaseTool, args: dict) -> str | None:
    if isinstance(tool.args_schema, dict):
        error = next(iter(Draft202012Validator(tool.args_schema).iter_errors(args)), None)
        if error is not None:
            # Never the message or instance: they echo the argument value, which may be a secret.
            path = ".".join(str(p) for p in error.absolute_path) or "(root)"
            return f"Invalid arguments: {path} failed {error.validator}"
    policy = (tool.metadata or {}).get("policy")
    if policy is None:
        return None
    for arg, rule in policy.args.items():
        if arg in args and (reason := await check_url(arg, args[arg], rule)):
            return reason
    return None
