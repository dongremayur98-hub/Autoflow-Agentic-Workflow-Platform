import pytest

from autoflow.policy import PolicyError, parse_server_policy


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
