import re

from tests.conftest import ROOT

READ = re.compile(r"""os\.(?:getenv|environ\.get|environ)\s*[(\[]\s*["']([A-Z][A-Z0-9_]+)["']""")
DOCUMENTED = re.compile(r"^#?\s*([A-Z][A-Z0-9_]+)=", re.MULTILINE)


def variables_read() -> set[str]:
    files = [*ROOT.glob("autoflow/**/*.py"), *ROOT.glob("mcp_servers/*.py"), ROOT / "main.py"]
    return {name for f in files for name in READ.findall(f.read_text())}


def variables_documented() -> set[str]:
    return set(DOCUMENTED.findall((ROOT / ".env.example").read_text()))


def test_env_example_documents_every_variable():
    read = variables_read()
    assert len(read) >= 12, "the scan found too few variables; the regex is broken"
    missing = read - variables_documented()
    assert not missing, f"add to .env.example: {sorted(missing)}"
