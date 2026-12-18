import json
import logging
import os
import re
import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from urllib.parse import urlsplit

FIELDS = ("request_id", "workflow_id", "run_attempt", "actor")
SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET")
MIN_SECRET_LENGTH = 8
REDACTED = "[redacted]"

_context: ContextVar[dict[str, str | int]] = ContextVar("log_context", default={})

PATTERNS = [
    re.compile(r"Bearer\s+\S+"),
    re.compile(r"://[^:/\s]+:[^@\s]+@"),
    re.compile(r"""(api[_-]?key|password|token|secret)["']?\s*[:=]\s*["']?[^\s"',]+""", re.IGNORECASE),
]


@contextmanager
def bind(**fields: str | int | None) -> Generator[None]:
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown log field: {sorted(unknown)[0]}")
    merged = {**_context.get(), **{k: v for k, v in fields.items() if v is not None}}
    token = _context.set(merged)
    try:
        yield
    finally:
        _context.reset(token)


def set_fields(**fields: str | int | None) -> None:
    # For a request: the context dies with the request's task, so there is nothing to restore.
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown log field: {sorted(unknown)[0]}")
    _context.set({**_context.get(), **{k: v for k, v in fields.items() if v is not None}})


def current() -> dict[str, str | int]:
    return dict(_context.get())


def secret_values() -> list[str]:
    values = [v for k, v in os.environ.items() if k.endswith(SECRET_SUFFIXES)]
    # Read at call time: tests and operators change the environment after import.
    if password := urlsplit(os.environ.get("DATABASE_URL", "")).password:
        values.append(password)
    return sorted({v for v in values if len(v) >= MIN_SECRET_LENGTH}, key=len, reverse=True)


def redact(text: str) -> str:
    for value in secret_values():
        text = text.replace(value, REDACTED)
    text = PATTERNS[0].sub(f"Bearer {REDACTED}", text)
    text = PATTERNS[1].sub(f"://{REDACTED}@", text)
    return PATTERNS[2].sub(lambda m: f"{m.group(1)}={REDACTED}", text)


STANDARD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
            **_context.get(),
        }
        for key, value in record.__dict__.items():
            if key not in STANDARD:
                line[key] = redact(value) if isinstance(value, str) else value
        if record.exc_info:
            line["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(line, default=str)


def configure_logging(level: str | None = None) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    # Uvicorn installs its own handlers and does not propagate: its lines would skip the JSON format and redaction.
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers[:] = []
        logger.propagate = True
    # The access log prints the raw URL with its query string; autoflow.request replaces it.
    logging.getLogger("uvicorn.access").disabled = True
    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
