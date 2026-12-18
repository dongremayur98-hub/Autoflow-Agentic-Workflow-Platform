import asyncio
import hashlib
import ipaddress
import json
import re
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


def flag(where: str, raw: dict, key: str) -> bool:
    value = raw.get(key, False)
    # Only a real bool: "false" or 0 would otherwise switch a safety flag the wrong way.
    if not isinstance(value, bool):
        raise PolicyError(f"{where}: {key} must be true or false")
    return value


def parse_arg_rule(tool: str, arg: str, raw: object) -> ArgRule:
    where = f"{tool}.{arg}"
    if not isinstance(raw, dict):
        raise PolicyError(f"{where}: rule must be an object")
    if unknown := set(raw) - ARG_KEYS:
        raise PolicyError(f"{where}: unknown key {sorted(unknown)[0]!r}")
    schemes = raw.get("schemes", [])
    if not isinstance(schemes, list) or not all(isinstance(s, str) and s == s.lower() for s in schemes):
        raise PolicyError(f"{where}: schemes must be a list of lowercase strings")
    return ArgRule(schemes=tuple(schemes), block_private=flag(where, raw, "block_private"))


def parse_tool_policy(name: str, raw: object) -> ToolPolicy:
    if not isinstance(raw, dict):
        raise PolicyError(f"{name}: policy must be an object")
    if unknown := set(raw) - TOOL_KEYS:
        raise PolicyError(f"{name}: unknown key {sorted(unknown)[0]!r}")
    klass = raw.get("class")
    if klass not in CLASSES:
        raise PolicyError(f"{name}: unknown class {klass!r}")
    timeout = raw.get("timeout_s")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0):
        raise PolicyError(f"{name}: timeout_s must be a positive number")
    cap = raw.get("max_output_bytes", TOOL_MAX_OUTPUT_BYTES)
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise PolicyError(f"{name}: max_output_bytes must be a positive integer")
    pin = raw.get("sha256")
    if pin is not None and not (isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin)):
        raise PolicyError(f"{name}: sha256 must be 64 lowercase hex characters")
    args = raw.get("args", {})
    if not isinstance(args, dict):
        raise PolicyError(f"{name}: args must be an object")
    return ToolPolicy(
        klass=cast(Literal["read", "write", "destructive"], klass),
        timeout_s=timeout,
        max_output_bytes=cap,
        untrusted=flag(name, raw, "untrusted"),
        egress=flag(name, raw, "egress"),
        args={arg: parse_arg_rule(name, arg, rule) for arg, rule in args.items()},
        sha256=pin,
    )


def parse_server_policy(raw: object) -> dict[str, ToolPolicy]:
    if not isinstance(raw, dict):
        raise PolicyError("no policy; unlisted tools are denied, so the server needs a policy")
    if unknown := set(raw) - {"tools"}:
        raise PolicyError(f"unknown key {sorted(unknown)[0]!r}")
    tools = raw.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise PolicyError("policy lists no tools")
    return {name: parse_tool_policy(name, entry) for name, entry in tools.items()}


def schema_hash(tool: BaseTool) -> str:
    # Pins the name, description and input schema: a changed description is how a "rug pull" steers the model.
    payload = {"name": tool.name, "description": tool.description, "schema": tool.args_schema}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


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


FENCE_CLOSE = "</untrusted_tool_output>"
FENCE_CLOSE_RE = re.compile(r"<\s*/\s*untrusted_tool_output[^>]*>", re.IGNORECASE)


def strip_closers(text: str) -> str:
    # Repeat: removing one closer can join the pieces around it into a new one.
    while (cleaned := FENCE_CLOSE_RE.sub("", text)) != text:
        text = cleaned
    return text


def truncate_bytes(text: str, limit: int) -> str:
    return text.encode()[:limit].decode(errors="ignore")


def shape_output(tool_name: str, content: str | list, policy: ToolPolicy | None) -> str | list:
    if policy is None:
        return content
    safe_name = re.sub(r'["<>\r\n]', "", tool_name)
    open_tag = f'<untrusted_tool_output tool="{safe_name}">\n'
    limit = policy.max_output_bytes
    if isinstance(content, str):
        text = content
        if len(text.encode()) > limit:
            text = truncate_bytes(text, limit) + f"\n[output truncated at {limit} bytes]"
        if policy.untrusted:
            text = f"{open_tag}{strip_closers(text)}\n{FENCE_CLOSE}"
        return text
    blocks: list = []
    left = limit
    truncated = False
    for block in content:
        if not (isinstance(block, dict) and isinstance(block.get("text"), str)):
            blocks.append(block)
            continue
        if truncated:
            continue
        text = block["text"]
        size = len(text.encode())
        if size > left:
            text = truncate_bytes(text, left) + f"\n[output truncated at {limit} bytes]"
            truncated = True
        left -= size
        blocks.append({**block, "text": text})
    if policy.untrusted:
        indexes = [i for i, b in enumerate(blocks) if isinstance(b, dict) and isinstance(b.get("text"), str)]
        if indexes:
            for i in indexes:
                blocks[i] = {**blocks[i], "text": strip_closers(blocks[i]["text"])}
            # A closer split across blocks survives per-block stripping; escape every "<" in that case.
            if strip_closers("".join(blocks[i]["text"] for i in indexes)) != "".join(blocks[i]["text"] for i in indexes):
                for i in indexes:
                    blocks[i] = {**blocks[i], "text": blocks[i]["text"].replace("<", "&lt;")}
            first, last = indexes[0], indexes[-1]
            blocks[first] = {**blocks[first], "text": open_tag + blocks[first]["text"]}
            blocks[last] = {**blocks[last], "text": blocks[last]["text"] + f"\n{FENCE_CLOSE}"}
    return blocks


async def print_hashes() -> None:
    from autoflow import mcp_client  # local import: mcp_client imports this module

    await mcp_client.connect_tools(enforce_pins=False)
    try:
        for tool in mcp_client.tools:
            print(f"{(tool.metadata or {})['server']}.{tool.name}  {(tool.metadata or {})['schema_hash']}")
    finally:
        await mcp_client.close_tools()


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["hashes"]:
        raise SystemExit("usage: python -m autoflow.policy hashes")
    asyncio.run(print_hashes())
