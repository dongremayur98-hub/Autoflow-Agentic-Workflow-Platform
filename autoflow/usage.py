import json
import os

from autoflow.models import RunEvent

TOKEN_FIELDS = ("input_tokens", "output_tokens")


def model_prices() -> dict[str, dict[str, float]]:
    # Read at call time, so a price change needs a restart of nothing but the variable.
    raw = os.environ.get("MODEL_PRICES", "{}")
    try:
        prices = json.loads(raw)
        return {
            m: {"input_per_mtok": float(p["input_per_mtok"]), "output_per_mtok": float(p["output_per_mtok"])}
            for m, p in prices.items()
        }
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError("MODEL_PRICES must be JSON like {\"model\": {\"input_per_mtok\": 0.1, \"output_per_mtok\": 0.5}}") from e


def price(model: str, input_tokens: int, output_tokens: int) -> float | None:
    found = model_prices().get(model)
    if found is None:
        return None
    return (input_tokens * found["input_per_mtok"] + output_tokens * found["output_per_mtok"]) / 1_000_000


def summarize(events: list[RunEvent]) -> dict:
    by_model: dict[str, dict] = {}
    errors = 0
    for event in events:
        if event.kind != "llm":
            continue
        if event.status == "error":
            # A call that failed has no tokens to price; it must not make the other calls' cost unknown.
            errors += 1
            continue
        model = event.detail.get("model", event.name)
        entry = by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "complete": True})
        entry["calls"] += 1
        if all(field in event.detail for field in TOKEN_FIELDS):
            entry["input_tokens"] += event.detail["input_tokens"]
            entry["output_tokens"] += event.detail["output_tokens"]
        else:
            # Without counts the cost would be a guess.
            entry["complete"] = False
    for model, entry in by_model.items():
        complete = entry.pop("complete")
        cost = price(model, entry["input_tokens"], entry["output_tokens"])
        entry["cost_usd"] = cost if complete else None
    costs = [entry["cost_usd"] for entry in by_model.values()]
    return {
        "llm_calls": sum(e["calls"] for e in by_model.values()),
        "llm_errors": errors,
        "input_tokens": sum(e["input_tokens"] for e in by_model.values()),
        "output_tokens": sum(e["output_tokens"] for e in by_model.values()),
        "total_tokens": sum(e["input_tokens"] + e["output_tokens"] for e in by_model.values()),
        "cost_usd": sum(costs) if costs and None not in costs else None,
        "by_model": by_model,
    }
