import os
import subprocess
import sys

from autoflow import config
from tests.conftest import ROOT


def test_importing_config_builds_no_model():
    code = "import autoflow.config as c, autoflow.nodes; print(c.get_llm.cache_info().currsize)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert result.stdout.strip() == "0"


def test_get_llm_is_cached(monkeypatch):
    calls = []

    def fake(model, **kwargs):
        calls.append((model, kwargs))
        return object()

    monkeypatch.setattr(config, "init_chat_model", fake)
    config.get_llm.cache_clear()
    try:
        assert config.get_llm() is config.get_llm()
    finally:
        config.get_llm.cache_clear()
    assert calls == [(os.environ["LLM_MODEL"], {"timeout": config.LLM_TIMEOUT_SECONDS})]
