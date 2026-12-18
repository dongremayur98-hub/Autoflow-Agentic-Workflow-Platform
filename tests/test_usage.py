import json

import pytest

from autoflow import usage
from autoflow.models import RunEvent


def llm_event(model: str, i: int | None, o: int | None) -> RunEvent:
    detail: dict = {"model": model}
    if i is not None and o is not None:
        detail |= {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}
    return RunEvent(kind="llm", name=model, status="ok", detail=detail)


@pytest.fixture
def prices(monkeypatch):
    monkeypatch.setenv("MODEL_PRICES", json.dumps({"priced": {"input_per_mtok": 0.1, "output_per_mtok": 0.5}}))


def test_price_known_model(prices):
    assert usage.price("priced", 1_000_000, 1_000_000) == pytest.approx(0.6)


def test_price_unknown_model_is_none(prices):
    assert usage.price("other", 10, 10) is None


def test_summarize_sums_tokens_per_model(prices):
    summary = usage.summarize([llm_event("priced", 10, 5), llm_event("priced", 20, 5), llm_event("other", 1, 1)])
    assert summary["llm_calls"] == 3
    assert (summary["input_tokens"], summary["output_tokens"], summary["total_tokens"]) == (31, 11, 42)
    assert summary["by_model"]["priced"]["calls"] == 2
    assert summary["by_model"]["priced"]["input_tokens"] == 30


def test_summarize_cost_is_none_if_any_model_is_unpriced(prices):
    summary = usage.summarize([llm_event("priced", 10, 5), llm_event("other", 1, 1)])
    assert summary["by_model"]["priced"]["cost_usd"] is not None
    assert summary["by_model"]["other"]["cost_usd"] is None
    assert summary["cost_usd"] is None


def test_summarize_cost_is_the_sum_when_every_model_is_priced(prices):
    summary = usage.summarize([llm_event("priced", 1_000_000, 0), llm_event("priced", 0, 1_000_000)])
    assert summary["cost_usd"] == pytest.approx(0.6)


def test_summarize_no_calls_has_no_cost(prices):
    summary = usage.summarize([RunEvent(kind="node", name="plan", status="ok", detail={})])
    assert summary["llm_calls"] == 0
    assert summary["cost_usd"] is None


def test_a_call_without_token_counts_makes_that_model_unpriced(prices):
    summary = usage.summarize([llm_event("priced", None, None)])
    assert summary["by_model"]["priced"]["cost_usd"] is None


def test_malformed_prices_name_the_variable(monkeypatch):
    monkeypatch.setenv("MODEL_PRICES", "{not json")
    with pytest.raises(ValueError, match="MODEL_PRICES"):
        usage.price("m", 1, 1)


def test_a_failed_llm_call_does_not_make_the_cost_unknown(prices):
    failed = RunEvent(kind="llm", name="priced", status="error", detail={"model": "priced", "error_class": "TimeoutError"})
    summary = usage.summarize([llm_event("priced", 1_000_000, 0), failed])
    assert summary["by_model"]["priced"]["cost_usd"] == pytest.approx(0.1)
    assert summary["by_model"]["priced"]["calls"] == 1
    assert summary["llm_errors"] == 1
