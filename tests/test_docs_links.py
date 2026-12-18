import re

import pytest

from tests.conftest import ROOT
from tests.test_env_example import variables_documented

DOCS = ["README.md", "docs/architecture.md", "docs/deployment.md"]
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
COMPOSE_ONLY = {"POSTGRES_PASSWORD"}


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_resolve(doc):
    path = ROOT / doc
    broken = [
        target
        for target in LINK.findall(path.read_text())
        if not target.startswith(("http://", "https://", "mailto:")) and not (path.parent / target).exists()
    ]
    assert not broken, f"{doc} links to files that do not exist: {broken}"


def test_readme_config_table_lists_every_env_var():
    readme = (ROOT / "README.md").read_text()
    missing = [name for name in sorted(variables_documented() - COMPOSE_ONLY) if f"`{name}`" not in readme]
    assert not missing, f"add to the README configuration table: {missing}"
