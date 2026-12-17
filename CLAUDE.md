# Autoflow: Agentic Workflow Platform

An AI platform that takes a business request, plans it, gets human approval, and runs multi-step workflows with tools. Stack: Python 3.12, LangChain (LLM layer), LangGraph (orchestration, state, human approval), MCP (external tools), FastAPI (API), PostgreSQL (persistence).

## Working with the user
- The user is learning while building. Explain each concept, and which course pattern it mirrors, **before** writing code. Write one file at a time.
- Keep comments to a minimum. Comment only a non-obvious *why* in one line; never restate what the code does. Explanations go in the chat, not in the code.
- **Keep this file current.** After every change that adds or alters a convention, command, dependency, file in the layout, tool or plugin, or finishes a phase, update CLAUDE.md in the same step.
- Code style follows https://github.com/techsimpluslearning/langgraph_course_2026: flat, readable files; a Pydantic state class; nodes as plain functions that return partial dicts; graph wiring written out with `add_node`, `add_edge` and `add_conditional_edges`. No clever abstractions.

## Conventions
- **LLM:** always use `init_chat_model(os.environ["LLM_MODEL"])` from `langchain.chat_models`. Never hard-code a provider class like `ChatGroq`. `LLM_MODEL` is `provider:model`; the default is `groq:openai/gpt-oss-20b`.
- **Structured output:** `llm.with_structured_output(Model, method="json_schema")`. Groq's default tool-calling mode can return `None` with gpt-oss. Check for `None` with an `if`, not `assert`.
- **Config:** read secrets and settings from `.env` with python-dotenv. Keep `.env.example` in sync when adding a variable.
- **DB:** SQLAlchemy 2.x with the psycopg 3 driver. `DATABASE_URL` in `.env` is `postgresql://...`; change it to `postgresql+psycopg://` for SQLAlchemy.
- **No side effects at import:** importing a module must not create tables, seed data, open connections, start MCP servers, or start an `input()` loop.
- **Async everywhere:** db, nodes, graph calls (`ainvoke`/`aget_state`), API endpoints and the CLI (`asyncio.run`). Never call blocking I/O from async code.
- **The graph is built once** in `autoflow/graph.py` and imported by the entry points: `main.py` (CLI) and `autoflow/api.py` (FastAPI).
- Every workflow uses its own `thread_id` (the workflow id). Never hard-code one.

## Layout (target)
```
autoflow/  __init__.py config.py state.py prompts.py nodes.py graph.py tools.py mcp_client.py db.py ledger.py execution.py api.py
mcp_servers/notes_server.py   # our MCP server (standalone: never imports autoflow)
mcp_servers.json              # which MCP servers to start; adding one needs no code change
main.py    # CLI entry point
alembic.ini  migrations/   # schema migrations: env.py, versions/0001_baseline.py
tests/     conftest.py (env vars, FakeLLM, `fake`, `fake_tools`, `ledger_tools`, `database`, `anyio_backend`) test_graph.py test_db.py test_migrations.py test_ledger.py test_execution.py test_main.py test_api.py test_tools.py test_notes_server.py
docs/superpowers/specs/   # design docs
docs/superpowers/plans/   # one plan per phase
```
Built so far: everything in the layout above.

## Graph (phases 1 and 4, reliability task 5)
`plan → approve_plan → execute ⇄ (approve_tools →) tools (⇄ reconcile)`; `execute` moves to the next step or `END` when a step's reply has no tool calls.
- `approve_plan` pauses with `interrupt({"kind": "plan", "request", "plan"})`: `yes`/`y` runs, `no`/`n` ends, any other text is feedback and goes back to `plan`.
- `execute` calls the LLM with the MCP tools bound. The step's tool conversation lives in `state.messages` (`add_messages` reducer) and is cleared with `RemoveMessage(REMOVE_ALL_MESSAGES)` when the step ends. After `MAX_TOOL_ROUNDS = 6` it must answer without tools. It gives any tool call with an empty id a `call_<uuid>` id before the reply is stored, because answers are matched to calls by id.
- A tool call needs approval unless its MCP annotations say `readOnlyHint: true` (missing annotations ⇒ approval). `approve_tools` pauses with `interrupt({"kind": "tool", "tool_calls": [{"name", "args"}]})` listing only those calls. `yes`/`y` runs them; anything else becomes a `ToolMessage` telling the LLM it was denied, not to retry, and to say so in its result. Read-only calls in the same batch still run.
- `tools_node(state, config)` runs every unanswered call through the ledger: an unknown tool becomes an error `ToolMessage`; otherwise `key = idempotency_key(thread_id, ai_message.id, index_in_message)`, `ledger.begin(...)`, then `next_action`: `reuse` returns `stored_message`, `run` (`restart` first if the row already existed) calls `execute_call`, `reconcile` marks the row `outcome_unknown`. A tool failure never stops the workflow (it becomes an error `ToolMessage`), but a ledger (DB) failure does: it propagates and the run stops.
- When a call ends `outcome_unknown` (a write timed out, or resume found a write still `started`), `tools` stops there and returns the messages done so far plus `outcome="needs_reconciliation"`, `error="<tool> may or may not have run"`; `route_after_tools` sends it to `reconcile`. Later calls in the batch wait.
- `reconcile` pauses with `interrupt({"kind": "reconcile", "calls": [{"tool", "args"}]})` for every `outcome_unknown` row of the workflow. Answers (case-insensitive, first word decides): `retry` runs the call again, `skip` tells the LLM it was not done, `done <text>` records `<text>` as the result without calling the tool. Anything else (including a bare `done`) asks again and changes nothing (the `interrupt` loops inside the node). It `ledger.resolve`s each row, clears `outcome`/`error` and goes back to `tools`.
- State: `outcome` (`""` | `"failed"` | `"needs_reconciliation"`) and `error`; nothing sets `failed` yet (Task 6 will).
- `plan` and `execute` carry `llm_retry` (`RetryPolicy`, 3 attempts, 1s backoff). `is_transient` in `nodes.py` retries 408/409/429/5xx and errors without a `status_code` (connection/timeout), never other 4xx. It reads `status_code` so it works for any provider. The provider SDK (Groq: 2 retries) retries underneath. A failed attempt writes nothing to state, so retrying is safe; tool calls are not retried.
- **Outcomes and guards:** `WorkflowState.outcome` is `""`, `"failed"` or `"needs_reconciliation"`, and `error` holds the reason. Only deterministic guards set `failed` (via `fail()` in `nodes.py`): an empty plan or one over `MAX_PLAN_STEPS = 10` (the graph ends before asking for approval, `route_after_plan`), a permanent LLM client error (`is_permanent`: integer `status_code` 400-499 that is not transient; the error is only "LLM request rejected (HTTP n)"), a step reply that is empty after `strip()`, and a malformed tool call that is still malformed at the round cap. A malformed call (`invalid_tool_calls` and no valid `tool_calls`) first gets a repair round (`MALFORMED_PROMPT`, counts as a tool round). A tool failure is never a workflow failure: the LLM handles it through error `ToolMessage`s. Other errors (a `None` plan, `RuntimeError`, exhausted transient retries) still propagate and leave the workflow `stopped` and resumable.
- **Status** (`workflow_status`, checked in this order): not found (no state) / awaiting approval (pending interrupt) / needs reconciliation (pending interrupt of kind `reconcile`) / stopped (nodes still to run, no interrupt) / failed (`outcome == "failed"`) / rejected (`decision == "reject"`) / completed (`plan` non-empty and `len(results) == len(plan)`) / failed (anything else: a finished graph with missing results is a bug, never a success). `failed` is not resumable: `/resume` returns 409. `route_after_execute` ends on `failed` and goes back to `execute` while a step is in progress (`state.messages` non-empty).
- The planner prompt lists the available tools. `config_for()` sets `recursion_limit=100`, because each tool round is two graph steps.

## Persistence (phase 2)
- **Schema is Alembic-managed.** `init_db` no longer creates tables: `check_schema()` compares `alembic_version` with `head_revision()` and raises `SchemaOutOfDate` ("Run: uv run alembic upgrade head"); `main.run` prints it and returns 1. Add a table or column by editing the model in `db.py` and running `uv run alembic revision --autogenerate -m "..."`, then review the file. `0001_baseline` creates `workflows` only if missing, so databases made by the old `create_all` are adopted without `alembic stamp`.
- `include_in_migrations` (in `db.py`) makes autogenerate ignore tables that aren't in `Base.metadata` (LangGraph's `checkpoint*`, `notes`). It lives in `db.py`, not `migrations/env.py`, because `env.py` runs migrations on import. `migrations/env.py` uses a sync engine on purpose: Alembic is a command-line tool, the one exception to "async everywhere".
- Known limit: `migrations/env.py` imports `autoflow.db`, which imports `autoflow.config`, which builds the LLM at import, so `alembic` needs `LLM_MODEL` and `GROQ_API_KEY` in `.env`.
- `autoflow/db.py` owns Postgres: the async SQLAlchemy `engine` and `workflows` table (id = thread_id, request, created_at) and a psycopg `AsyncConnectionPool` created with `open=False`.
- `await init_db(graph)` opens the pool, sets up the LangGraph checkpoint tables, attaches `AsyncPostgresSaver(pool)` as `graph.checkpointer`, and checks the schema is at Alembic `head` (Alembic owns our tables) (the saver binds to the running event loop, so it can't be created at import). Only entry points call it; `await close_db()` closes the pool and engine. It tries one plain connection first, so a stopped Postgres fails fast with no pool retry spam.
- Workflow status is never stored. `workflow_status(await graph.aget_state(config))` in `graph.py` derives it: not found / awaiting approval / needs reconciliation (pending interrupt has `kind == "reconcile"`) / stopped / rejected / completed.
- Recovery (phase 5): `stopped` means unfinished work and no pending approval. That covers retries that ran out, a Ctrl-C and a crashed process. `await run_graph(graph, None, config)` resumes it from the last checkpoint; finished steps aren't redone. A tool batch that dies midway checkpoints nothing, so on resume `tools` runs again and the ledger decides per call: a call that finished is reused from its row (never re-run); a read-only or idempotent call left unfinished runs again (with the same key); a non-idempotent write left unfinished is never re-run silently: the workflow pauses as `needs reconciliation` and a human answers.
- Known limit: `stopped` can't be told apart from "running in another process" (the API's `running` set is per process). `main.py open` asks "Resume?" for that reason; `POST /resume` can't ask. Fix when it matters: a Postgres advisory lock held for the length of each run, which would also lift the single-worker limit.
- `config_for(workflow_id)` in `graph.py` builds the `thread_id` config; both entry points use it.
- `run_graph(graph, payload, config)` in `graph.py` is the only way entry points run the graph: it calls `ainvoke(..., durability="sync")`, because LangGraph's default `"async"` writes checkpoints in the background and a crash can lose the last one. `api.run` and `main.drive` use it; tests of graph logic may still call `graph.ainvoke` directly.
- Known limit: reads can repeat on a concurrent resume until Phase 4 leases; the ledger guarantees one creation per call and writes never run twice.
- Known limit: ledger writes commit separately from checkpoints, so a DB outage between the two leaves a `started` row that the next resume treats as unknown.

## Execution ledger (reliability upgrade, task 2)
- `tool_executions` table (`ToolExecution` in `db.py`, migration `0002`): one row per tool call, unique `idempotency_key` = `ledger.idempotency_key(workflow_id, message_id, index)` (sha256; never uses the provider's call id), plus `args`/`args_hash`, `write`, `status`, `attempt`, `result`/`error` (JSONB/text), `started_at`/`finished_at`. No foreign key to `workflows` until Phase 4 (graph tests use threads without workflow rows).
- `autoflow/ledger.py`: plain module-level async functions (call them as `ledger.begin(...)` so tests can patch the module); each opens its own `AsyncSession(engine)` and commits before returning, so a row is durable before the tool runs. `begin` is `INSERT ... ON CONFLICT DO NOTHING` and returns `(row, created)`, so concurrent callers get exactly one `created=True`. Also `restart`, `finish`, `unknown_for`, `resolve` (`retry`/`done`/`skip`, else `ValueError`; it only changes an `outcome_unknown` row and raises `ValueError` for any other, so a stray call can't flip a finished row).
- Statuses: `started`, `succeeded`, `failed_permanent`, `failed_transient`, `outcome_unknown`, `skipped`, `retry_approved`.
- `next_action(row, created, safe)`: created or `retry_approved` -> `run`; `succeeded`/`failed_permanent`/`skipped` -> `reuse`; `started`/`outcome_unknown`/`failed_transient` -> `run` if `safe` (read-only or idempotent) else `reconcile` (ask a human).

## Tool execution (reliability upgrade, task 3)
- Config: `TOOL_TIMEOUT_SECONDS` (default 30, one tool call) and `LLM_TIMEOUT_SECONDS` (default 60, passed as `timeout=` to `init_chat_model`) in `.env`/`.env.example`.
- `autoflow/execution.py`: `execute_call(tool, call, key, safe)` runs one call under `asyncio.timeout(TOOL_TIMEOUT_SECONDS)`, tries up to `TOOL_MAX_ATTEMPTS` (3) times only when `safe`, with `BACKOFF_BASE * 2**attempt` plus up to 50% jitter, and records the outcome via `ledger.finish` (called outside the error handling, so a DB failure propagates). `stored_message(row, call)` rebuilds the `ToolMessage` for a finished row (`succeeded`/`failed_permanent`/`skipped`). Tests monkeypatch `autoflow.execution.TOOL_TIMEOUT_SECONDS` (`test_execution.py` defaults to 0.3s and the `short_timeout` fixture sets 0.05s for tests that need a timeout to fire), `TOOL_MAX_ATTEMPTS` and `BACKOFF_BASE`.
- `classify(exc)`: transient = `TimeoutError`, `ConnectionError`, `OSError`, anyio closed/broken stream, `McpError` code 408 (client request timeout) or -32000 (connection closed); everything else (including `ToolException`) is permanent. A server-side tool error does not raise: the MCP adapter returns a `ToolMessage` with `status="error"`, which is permanent too.
- A timeout reads "timed out after N seconds"; for a write (a non-safe call, or an idempotent write that timed out on every attempt) the message adds that the result is unknown and the action may or may not have been done.
- `safe` = `tools.is_safe_to_repeat(tool)`: read-only, or the tool accepts an idempotency key.

| Outcome | Ledger status | Retried? | Message to the LLM |
|---|---|---|---|
| success | `succeeded` (result = message content, str or content blocks, stored as-is) | no | the result |
| permanent error or server-reported error | `failed_permanent` | no | error "Tool failed: ..." |
| transient error, safe tool, attempts used up | `failed_transient` | up to 3 attempts | error "Tool failed: ..." |
| transient error, unsafe write | `outcome_unknown` | never (it may have happened) | error saying the result is unknown |

- `idempotency_key` convention for MCP servers: a tool that wants safe retries declares an optional argument named exactly `idempotency_key` and ignores a key it has already seen. `connect_tools` adds such tools to `mcp_client.idempotent` and removes the argument from the schema, so the LLM never sees it; `execute_call` injects the ledger key. `idempotent` is cleared in `close_tools`; read it at call time.

## API (phase 3)
- `autoflow/api.py`: `POST /workflows` (201, returns the plan) · `POST /workflows/{id}/answer` (404 unknown, 409 unless awaiting approval or needs reconciliation) · `POST /workflows/{id}/resume` (404 unknown, 409 unless `stopped`; continues from the last checkpoint and returns the usual `WorkflowOut`, `stopped` again with `error` if it fails again) · `GET /workflows/{id}` · `GET /workflows` (newest 20).
- Endpoints are `async def`. Requests block until the graph pauses or ends; approving waits until the next pause or the end.
- Every workflow response is `WorkflowOut` (id, request, status, plan, results, pending, interrupt_id, error); `error` falls back to the state's `error`, so `failed` and `needs reconciliation` workflows show their reason (the CLI prints `Workflow failed: <error>`). `pending` is the interrupt payload (`kind` "plan", "tool" or "reconcile"), so a UI knows what it is answering. `POST .../answer` must echo `interrupt_id`; a stale one gets 409, so a retried or second-tab "yes" can't approve something the user never saw. An LLM error returns 200 with status `stopped` and `error` set, not a 500.
- The lifespan runs `init_db(graph)` and `connect_tools()` at startup, and `close_tools()` and `close_db()` at shutdown. Interactive docs: `/docs`.
- While a request is executing a workflow, the API reports status `running` (an in-process `running` set). `claim(id, wanted_statuses, interrupt_id=None)` (a tuple; the 409 message names the first) is the one guard for both `/answer` and `/resume`: under an `asyncio.Lock` it checks the status (and the approval id) and marks the workflow running, so "check, then mark running" is atomic and a double-clicked answer or resume gets 409 instead of running twice. This only holds for a single uvicorn worker; multiple workers would need a Postgres advisory lock.

## MCP tools (phase 4)
- `mcp_servers.json` lists stdio servers in `MultiServerMCPClient` format: `notes` (ours) and `fetch` (official, run with `uvx mcp-server-fetch`, downloaded on first use).
- `autoflow/mcp_client.py`: `connect_tools()` opens one long-lived session per server and fills the module-level `tools` list; `close_tools()` closes them. A server that can't start raises `ToolServerError` naming it. The CLI prints one line; the API fails at startup. `main.py history` doesn't start servers.
- A server gets only the env vars listed under its `env` (`${VAR}` is expanded; a missing var fails fast). Secrets like `GROQ_API_KEY` never reach third-party servers. Servers run with the repo root as `cwd`.
- `autoflow/tools.py`: `is_read_only(tool)` reads `tool.metadata["readOnlyHint"]`; `find_tool(name)`. Always read `mcp_client.tools` at call time, so tests can swap it.
- `mcp` is pinned to 1.x (`>=1.24,<2`) because `langchain-mcp-adapters` 0.3.2 requires it, so the notes server uses `FastMCP` and camelCase `ToolAnnotations(readOnlyHint=...)`. The fetch server runs in its own `uvx` env on mcp 2.x; the protocol is compatible.
- The notes server's tools: `search_notes`, `read_note` (read-only), `save_note`, `delete_note` (`destructiveHint`). `save_note` takes an optional `idempotency_key` (hidden from the LLM): a key already used returns the earlier `{"id"}` and saves nothing (`INSERT ... ON CONFLICT DO NOTHING`, race-safe); no key (or an empty or blank one) always inserts. Notes live in the `notes` table, which the server creates on start; `create_tables()` also adds the `idempotency_key` column and unique index to an existing table, because the server is standalone and doesn't use Alembic.
- **Threat model:** read-only tools run without asking. So a prompt-injected web page could get the model to `search_notes` and then `fetch` a URL carrying the results, and a third-party server can falsely mark a write tool read-only (MCP annotations are untrusted hints). Mitigation: set `"approval": "always"` on a server in `mcp_servers.json` to ignore its annotations and ask before every call. The default is `"annotations"`, and `fetch` deliberately keeps it for the demo.

## Testing
- Tests swap the model with the `fake` fixture from `tests/conftest.py`; they never call a real LLM.
- Graph logic tests compile `builder` with `InMemorySaver`; `tests/test_db.py` uses Postgres.
- The session `database` fixture runs `alembic upgrade head` on `autoflow_test` before `init_db`. `tests/test_migrations.py` (sync tests) checks models and migrations agree, downgrade/upgrade, and baseline adoption; each leaves the database at `head`.
- Tests need Postgres running and the `autoflow_test` database; conftest forces `DATABASE_URL` to it, so tests never touch `autoflow`.
- `[tool.pytest.ini_options] pythonpath = ["."]` lets tests import `autoflow` without installing it.
- Async tests use anyio's pytest plugin (`pytestmark = pytest.mark.anyio`). The session-scoped `anyio_backend` keeps one event loop for the whole run, because the async pool is bound to the loop that opened it.
- A psycopg pool can't be reopened once closed: the session-scoped `database` fixture in conftest is the only place tests open and close it. Tests that call `main.run()` must stub `init_db`/`close_db`.
- API tests use `httpx.AsyncClient(transport=ASGITransport(app=app))`, which skips the lifespan and shares the test's loop (not `TestClient`, which runs its own loop).
- `fake_tools` swaps `mcp_client.tools` for `lookup` (read-only), `save` (no annotations) and `boom` (raises). `FakeLLM.replies` scripts tool-call replies; `FakeLLM.failures` is a list of exceptions raised one per LLM call (planner or step) before it succeeds, and `FakeLLM.attempts` counts every call (a `None` in `failures` lets that call succeed). `fake_tools` is async, needs `database` and truncates `tool_executions`, because `tools_node` records every call. `crash_once` (on top of `fake_tools`) adds a read-only `crash` tool that raises a `BaseException` the first time, to simulate the process dying mid tool batch; it returns the exception class. `finish_fails_once` makes the first `ledger.finish(..., SUCCEEDED)` raise `RuntimeError("database down")`, leaving a write that ran with its row `started` (the reconciliation case). `ledger_tools` (needs `database`, truncates `tool_executions`) swaps in `lookup`, `save`, `slow_save`, `flaky_lookup`, `save_once` (idempotent) and `rich` (content blocks) and returns a `LedgerTools` object (`calls`, `invocations`, `keys_received`, `fail_first`, `slow_first`); slow or flaky tools are async so a timeout can cancel them. Retry tests wait for real backoff (a few seconds); `fail_on_step = RuntimeError` is instant because `RuntimeError` is never retried. `tests/test_tools.py` starts the real notes server over stdio against `autoflow_test`.
- Simulate Ctrl-C in async tests by cancelling the task (that's what `asyncio.run` does), not by raising `KeyboardInterrupt` inside a task.

## Commands
- Install a dependency: `uv add <pkg>`
- Migrate the database: `uv run alembic upgrade head` (`alembic.ini` uses `%(here)s`, so `alembic -c <path>/alembic.ini` works from any directory) (run it first on a new or behind database) · new migration: `uv run alembic revision --autogenerate -m "..."`
- Run the CLI: `uv run python main.py` (new workflow) · `main.py history` · `main.py open <id>` (on a `stopped` workflow it asks "Resume?" first, then continues; on `needs reconciliation` it lists the calls and asks `retry / skip / done <what the result was>`)
- Run the API: `uv run uvicorn autoflow.api:app --reload`, then open http://127.0.0.1:8000/docs
- MCP servers start automatically with `new`, `open` and the API; the fetch server needs `uvx` (ships with uv) and network on first run.
- Tests: `uv run pytest`
- Type check: `uv run pyright`
- Postgres (Homebrew): `brew services start|stop postgresql@16`; database `autoflow`; test database `autoflow_test` (`createdb autoflow_test` once)

## Dependencies
- Runtime: alembic, langchain, langgraph, langchain-groq, pydantic, python-dotenv, sqlalchemy[asyncio], psycopg[binary,pool], langgraph-checkpoint-postgres, fastapi, uvicorn, mcp (1.x), langchain-mcp-adapters
- Dev: pytest, pyright (configured under `[tool.pyright]` in pyproject.toml to use `.venv`); httpx and anyio come in transitively

## Claude Code plugins (project scope, in `.claude/settings.json`)
- **context7:** look up current LangChain/LangGraph/FastAPI docs before writing code against them; these APIs change often.
- **superpowers:** use `writing-plans` before each phase, `test-driven-development` for features, `systematic-debugging` for failures.
- **pyright-lsp:** live type checking; needs `pyright-langserver` on PATH (installed with `uv tool install pyright`).
- Decided against: ECC (everything-claude-code). It is too large and overlaps with superpowers.

## Phases
0 setup ✅ · 1 core graph in the CLI (plan → approve → execute) ✅ · 2 Postgres checkpointer + history ✅ · 3 FastAPI ✅ · 4 MCP tools ✅ · 5 retries and recovery ✅ · 6 tests and logging (superseded by roadmap phases 3 to 6) · upgrade phase 2 (execution reliability) ✅

Upgrade roadmap (reliability, security, approvals, backend, observability, portfolio): `docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md`. Upgrade phase 2 (execution reliability) is done; its plan is `docs/superpowers/plans/2026-12-17-upgrade-phase-2-execution-reliability.md`. Next: roadmap phases 3 to 6 (security and approvals, backend and database, observability, production readiness).
