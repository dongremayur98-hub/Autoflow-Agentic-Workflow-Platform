import asyncio
import io
import json
import logging
import os
import subprocess
import sys

import pytest

from autoflow import observability
from autoflow.observability import JsonFormatter, bind, configure_logging, current, redact

pytestmark = pytest.mark.anyio

KEY = "gsk_supersecretvalue123"


def log_line(message: str, **kwargs) -> dict:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test.observability")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        logger.info(message, **kwargs)
    finally:
        logger.removeHandler(handler)
    return json.loads(stream.getvalue())


def test_bind_sets_and_restores_fields():
    with bind(workflow_id="w1"):
        assert current() == {"workflow_id": "w1"}
    assert current() == {}


async def test_bind_is_isolated_between_tasks():
    seen = {}

    async def run(name: str):
        with bind(workflow_id=name):
            await asyncio.sleep(0.01)
            seen[name] = current()

    await asyncio.gather(run("a"), run("b"))
    assert seen == {"a": {"workflow_id": "a"}, "b": {"workflow_id": "b"}}


def test_bind_rejects_unknown_field():
    with pytest.raises(ValueError):
        with bind(password="x"):
            pass


def test_json_line_has_context_and_message():
    with bind(request_id="r1"):
        line = log_line("hello")
    assert line["message"] == "hello"
    assert line["level"] == "INFO"
    assert line["request_id"] == "r1"
    assert line["logger"] == "test.observability"


@pytest.mark.parametrize(
    "text",
    [
        f"key is {KEY}",
        "Authorization: Bearer af_abc123",
        "Bearer af_abc123",
        "postgresql://user:hunter2@host/db",
        "api_key=sk-123",
        '"password": "hunter2"',
    ],
)
def test_redact_removes(text, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    out = redact(text)
    assert "[redacted]" in out
    for secret in (KEY, "af_abc123", "hunter2", "sk-123"):
        assert secret not in out


def test_redact_uses_any_env_var_ending_api_key(monkeypatch):
    monkeypatch.setenv("OTHER_API_KEY", "abcdefgh-12345")
    assert "abcdefgh-12345" not in redact("x abcdefgh-12345 y")


def test_redact_leaves_ordinary_text_alone(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "1")
    text = "workflow 1 completed in 12 ms"
    assert redact(text) == text


def test_exception_traceback_is_redacted(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test.observability.exc")
    logger.addHandler(handler)
    try:
        try:
            raise RuntimeError(f"bad key {KEY}")
        except RuntimeError:
            logger.exception("failed")
    finally:
        logger.removeHandler(handler)
    line = json.loads(stream.getvalue())
    assert "exc" in line
    assert KEY not in stream.getvalue()


def test_configure_logging_is_idempotent():
    root = logging.getLogger()
    saved = root.handlers[:]
    try:
        configure_logging()
        configure_logging()
        ours = [h for h in root.handlers if isinstance(h.formatter, JsonFormatter)]
        assert len(ours) == 1
    finally:
        root.handlers[:] = saved


def test_import_installs_nothing():
    code = (
        "import logging; before = list(logging.getLogger().handlers); "
        "import autoflow.observability; assert logging.getLogger().handlers == before"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr



def test_extra_fields_are_in_the_json_line_and_redacted(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    line = log_line("req", extra={"status": 200, "path": f"/x/{KEY}"})
    assert line["status"] == 200
    assert KEY not in line["path"]


def test_set_fields_updates_the_current_context_without_restoring():
    async def inner():
        observability.set_fields(actor="alice")
        return current()

    assert asyncio.run(inner()) == {"actor": "alice"}
    assert current() == {}


def test_configure_logging_routes_uvicorn_through_the_json_handler_and_drops_its_access_log():
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = {n: (logging.getLogger(n).handlers[:], logging.getLogger(n).propagate, logging.getLogger(n).disabled) for n in names}
    root_saved = logging.getLogger().handlers[:]
    try:
        for n in names:
            logging.getLogger(n).addHandler(logging.StreamHandler())
            logging.getLogger(n).propagate = False
        configure_logging()
        for n in ("uvicorn", "uvicorn.error"):
            assert logging.getLogger(n).handlers == [] and logging.getLogger(n).propagate is True
        assert logging.getLogger("uvicorn.access").disabled is True
    finally:
        logging.getLogger().handlers[:] = root_saved
        for n, (handlers, propagate, disabled) in saved.items():
            logging.getLogger(n).handlers[:] = handlers
            logging.getLogger(n).propagate = propagate
            logging.getLogger(n).disabled = disabled
