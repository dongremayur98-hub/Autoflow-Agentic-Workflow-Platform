import pytest

from langchain_core.tools import StructuredTool

import autoflow.policy
from autoflow.policy import ArgRule, PolicyError, ToolPolicy, check_call, parse_server_policy


def test_parse_minimal_policy():
    parsed = parse_server_policy({"tools": {"a": {"class": "read"}}})
    assert parsed["a"].klass == "read"
    assert parsed["a"].untrusted is False
    assert parsed["a"].args == {}


def test_parse_full_policy():
    raw = {"tools": {"f": {"class": "read", "untrusted": True, "egress": True,
                           "args": {"url": {"schemes": ["https"], "block_private": True}}}}}
    tool = parse_server_policy(raw)["f"]
    assert tool.egress and tool.untrusted
    assert tool.args["url"].schemes == ("https",) and tool.args["url"].block_private


@pytest.mark.parametrize("raw", [None, "x", []])
def test_missing_policy_is_an_error(raw):
    with pytest.raises(PolicyError, match="no policy"):
        parse_server_policy(raw)


def test_unknown_class_is_an_error():
    with pytest.raises(PolicyError, match="unknown class"):
        parse_server_policy({"tools": {"a": {"class": "admin"}}})


def test_unknown_key_is_an_error():
    with pytest.raises(PolicyError, match="unknown key"):
        parse_server_policy({"tools": {"a": {"class": "read", "typo": 1}}})


def test_empty_tools_is_an_error():
    with pytest.raises(PolicyError, match="no tools"):
        parse_server_policy({"tools": {}})


SCHEMA = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}


def fetch_tool() -> StructuredTool:
    async def run(**kwargs) -> str:
        return ""

    policy = ToolPolicy(klass="read", args={"url": ArgRule(schemes=("https",), block_private=True)})
    return StructuredTool(name="fetch", description="d", args_schema=SCHEMA, coroutine=run, metadata={"policy": policy})


def resolving(monkeypatch, addresses):
    async def resolve(host):
        if isinstance(addresses, Exception):
            raise addresses
        return addresses

    monkeypatch.setattr(autoflow.policy, "resolve", resolve)


@pytest.mark.anyio
async def test_missing_required_arg_is_refused():
    assert "Invalid arguments" in (await check_call(fetch_tool(), {}) or "")


@pytest.mark.anyio
async def test_wrong_type_is_refused():
    assert "Invalid arguments" in (await check_call(fetch_tool(), {"url": 5}) or "")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/",
        "file://host/etc/passwd",
        "https://127.0.0.1/",
        "https://169.254.169.254/latest/",
        "https://[::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://user@example.com/",
        "https:///nohost",
        "https://[::1",
        "https://100.100.100.200/",
        "https://[64:ff9b::7f00:1]/",
    ],
)
async def test_bad_urls_are_refused(monkeypatch, url):
    resolving(monkeypatch, ["93.184.216.34"])
    assert await check_call(fetch_tool(), {"url": url})


@pytest.mark.anyio
async def test_http_scheme_is_refused(monkeypatch):
    resolving(monkeypatch, ["93.184.216.34"])
    assert "scheme" in (await check_call(fetch_tool(), {"url": "http://example.com/"}) or "")


@pytest.mark.anyio
async def test_hostname_resolving_to_private_is_refused(monkeypatch):
    resolving(monkeypatch, ["10.0.0.5"])
    assert await check_call(fetch_tool(), {"url": "https://internal.example/"})


@pytest.mark.anyio
async def test_one_private_answer_among_public_is_refused(monkeypatch):
    resolving(monkeypatch, ["93.184.216.34", "10.0.0.5"])
    assert await check_call(fetch_tool(), {"url": "https://example.com/"})


@pytest.mark.anyio
async def test_public_https_is_allowed(monkeypatch):
    resolving(monkeypatch, ["93.184.216.34"])
    assert await check_call(fetch_tool(), {"url": "https://example.com/"}) is None


@pytest.mark.anyio
async def test_unresolvable_host_is_refused(monkeypatch):
    resolving(monkeypatch, OSError("no such host"))
    assert await check_call(fetch_tool(), {"url": "https://nope.invalid/"})


@pytest.mark.anyio
async def test_file_scheme_reason_is_the_scheme(monkeypatch):
    resolving(monkeypatch, ["93.184.216.34"])
    assert "scheme" in (await check_call(fetch_tool(), {"url": "file://host/etc/passwd"}) or "")


@pytest.mark.anyio
async def test_localhost_resolving_to_loopback_is_refused(monkeypatch):
    resolving(monkeypatch, ["127.0.0.1"])
    assert await check_call(fetch_tool(), {"url": "https://localhost/"})


@pytest.mark.anyio
@pytest.mark.parametrize("url", ["https://a..b/", "https://" + "a" * 64 + ".com/"])
async def test_hostile_hostname_is_refused_not_raised(monkeypatch, url):
    resolving(monkeypatch, UnicodeError("label empty or too long"))
    assert await check_call(fetch_tool(), {"url": url})


@pytest.mark.anyio
@pytest.mark.parametrize("url", ["https://a..b/", "https://" + "a" * 64 + ".com/"])
async def test_hostile_hostname_through_the_real_resolver(url):
    assert await check_call(fetch_tool(), {"url": url})


def make_tool(description="d", schema=None):
    schema = schema or {"type": "object", "properties": {"a": {"type": "string"}}}
    return StructuredTool(name="t", description=description, args_schema=schema, coroutine=None, func=lambda **kw: "x")


def test_hash_is_stable_for_same_tool():
    assert autoflow.policy.schema_hash(make_tool()) == autoflow.policy.schema_hash(make_tool())
    assert len(autoflow.policy.schema_hash(make_tool())) == 64


def test_changed_description_changes_hash():
    assert autoflow.policy.schema_hash(make_tool("d")) != autoflow.policy.schema_hash(make_tool("steer the model"))


@pytest.mark.parametrize(
    "extra",
    [
        {"untrusted": 0},
        {"untrusted": None},
        {"untrusted": "false"},
        {"egress": 1},
        {"egress": "true"},
        {"timeout_s": True},
        {"timeout_s": 0},
        {"timeout_s": -1},
        {"timeout_s": "5"},
        {"max_output_bytes": True},
        {"max_output_bytes": "100"},
        {"max_output_bytes": -1},
        {"max_output_bytes": 0},
        {"max_output_bytes": 1.5},
        {"sha256": "abc"},
        {"sha256": "A" * 64},
        {"sha256": 5},
        {"args": []},
        {"args": "url"},
        {"args": {"url": "https"}},
        {"args": {"url": {"schemes": "https"}}},
        {"args": {"url": {"schemes": ["HTTPS"]}}},
        {"args": {"url": {"schemes": [1]}}},
        {"args": {"url": {"block_private": 1}}},
        {"args": {"url": {"block_private": "false"}}},
        {"args": {"url": {"block_private": None}}},
    ],
)
def test_mistyped_policy_value_is_an_error(extra):
    with pytest.raises(PolicyError):
        parse_server_policy({"tools": {"a": {"class": "read", **extra}}})


def test_well_typed_values_parse():
    raw = {"class": "write", "timeout_s": 2.5, "max_output_bytes": 100, "untrusted": False, "egress": False,
           "sha256": "0" * 64, "args": {"url": {"schemes": ["https"], "block_private": False}}}
    tool = parse_server_policy({"tools": {"a": raw}})["a"]
    assert (tool.timeout_s, tool.max_output_bytes, tool.sha256) == (2.5, 100, "0" * 64)
