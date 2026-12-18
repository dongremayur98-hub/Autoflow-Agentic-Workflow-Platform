# Observability

Reference for Autoflow, phase 5. Logging first; run events, usage and cost are added in later sections.

## Logging
- `autoflow/observability.py` is stdlib `logging` with a JSON formatter: one object per line on stderr with `ts`, `level`, `logger`, `message`, the bound context fields and `exc` (traceback) when present.
- `configure_logging()` is called by the API lifespan and `autoflow.worker.main` only; importing the module installs nothing. `LOG_LEVEL` (default `INFO`) is read from the environment, not `autoflow.config`, because `config` builds the LLM at import.
- Context: `with bind(workflow_id=..., run_attempt=...)` sets fields through `contextvars` (each asyncio task has its own copy). Allowed fields: `request_id`, `workflow_id`, `run_attempt`, `actor`; any other name raises `ValueError`.
- Redaction (`redact`, applied to `message` and `exc`): values of environment variables ending `_API_KEY`, `_TOKEN` or `_SECRET` (8+ characters, read at call time), the password in `DATABASE_URL`, `Bearer <token>`, `user:password@` in URLs, and `api_key=`, `password:`, `token=`, `secret=` pairs. Only known secrets and these patterns are removed: free text a tool returned is not scrubbed.
- Alembic: `migrations/env.py` skips `fileConfig` when the `Config` has `attributes["configure_logger"] = False` (tests do), because `fileConfig` replaces the root handlers.

## Where logs come from
| Logger | Record | Extra fields |
|---|---|---|
| `autoflow.request` | one per HTTP request, after the response | `method`, `path` (the route template, never the query string), `status`, `duration_ms`, `actor` (name, once authenticated); `request_id` from the context |
| `autoflow.service` | `run started`, `run ended with status X`, `run failed: <class>`, `run lost its lease`, `lease lost: heartbeat ended ...` | `workflow_id` and `run_attempt` from the context |
| `autoflow.worker` | `worker iteration failed` (ERROR, with traceback) | none |
- `configure_logging` also clears the handlers of the `uvicorn` and `uvicorn.error` loggers (so they use the JSON handler and redaction) and disables `uvicorn.access`, whose lines carry the raw URL; `autoflow.request` replaces it.
- Extra fields passed with `extra={...}` appear in the JSON line, strings redacted.
- The API sets `request_id` in its middleware and `actor` in `current_actor` (`set_fields`); the service binds `workflow_id` and `run_attempt` for the whole run.

## Run events (`run_events`)
- Operational trace, separate from `audit_events` (security facts, append-only). One row per event: `ts`, `workflow_id`, `run_attempt`, `kind` (`node`, `llm`, `tool`, `retry`, `approval`), `name`, `status` (`ok`/`error`), `duration_ms`, `detail` (JSON).
- `runlog.record(kind, name, *, status, duration_ms, workflow_id, run_attempt, **detail)` is the only writer. `workflow_id` and `run_attempt` default to the bound log context. String values in `detail` are redacted and NULs stripped. It never raises: a failed insert logs `run event dropped (<class>)` and the run goes on, so the trace is lossy by design.
- No foreign key to `workflows` (an event write must not be able to fail a run); `retention.purge_finished` deletes a purged workflow's events. `audit_events` is still kept.

## Trace handler (`tracing.py`)
- `config_for(workflow_id, fence)` puts a `TraceHandler(workflow_id)` in `config["callbacks"]`; LangGraph runs it for every node, and it is inherited by LLM calls inside a node (checked by `test_callbacks_reach_an_llm_call_inside_a_graph_node`). It is built per run, so its retry bookkeeping is per run. A handler error never fails a run (`raise_error` is off, and `runlog.record` never raises).
- `node` event: `name` = graph node, `duration_ms`. A pause for approval is `status ok` with `detail.paused = true` (it is a `GraphInterrupt`, not a failure). A failure is `status error` with `detail.error_class` (class only, never the message).
- `retry` event: written when a node starts again after an error in the same run; `detail.attempt` is the attempt number.
- `llm` event: `name` = model, `duration_ms`, `detail` with `model` and, when the provider reports `usage_metadata`, `input_tokens`, `output_tokens`, `total_tokens`. Missing usage means the token fields are absent, not zero. The test `FakeLLM` is not a LangChain model, so it produces node events only.

## Tool, retry and approval events; usage and cost
- `execution.run_attempts` writes a `tool` event per attempt (`name` = tool, `duration_ms`, `status`, `detail`: `attempt`, `safe`, and `classification` `transient`/`permanent` on failure) and a `retry` event before each backoff sleep (`detail`: `attempt` = the next attempt, `delay_s`). Args and results are never in `detail`. `execution.sleep` is the module-level sleep tests replace.
- `approvals.request` writes an `approval` event (`name` = plan or tool batch, `detail.approval_id`) only when it creates the row, not on an idempotent re-request. Decisions are `approval_decided` rows in `audit_events`.
- `usage.summarize(events)` gives `llm_calls`, token totals and `by_model`. Cost comes from `MODEL_PRICES` (JSON env var, USD per million tokens: `{"model": {"input_per_mtok": .., "output_per_mtok": ..}}`, read at call time; malformed JSON raises `ValueError` naming the variable). A model with no price, or a call with no token counts, has `cost_usd: null`; the total is `null` unless every model has a cost. A cost is never guessed and never `0` for "unknown". Failed LLM calls (`status error`) are counted in `llm_errors` and do not affect token or cost totals.
- Tool error text is redacted (`execution.error_message`) before it reaches the model, the checkpoint and the ledger; tool *output* and args are not (see known-limits).
