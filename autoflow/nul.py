from typing import Any


def strip_nul(value: Any) -> Any:
    # Postgres rejects \u0000 in jsonb and 0x00 in text, and a tool (fetch) can return either.
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [strip_nul(v) for v in value]
    if isinstance(value, dict):
        return {strip_nul(k): strip_nul(v) for k, v in value.items()}
    return value
