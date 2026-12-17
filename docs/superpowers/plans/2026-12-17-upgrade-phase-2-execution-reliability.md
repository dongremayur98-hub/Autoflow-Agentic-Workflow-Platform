# Upgrade Phase 2: Execution Reliability — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tool call is recorded before it runs, so a crash, a timeout or a repeated resume can never silently run a write twice; failures end in an explicit `failed` or `needs reconciliation` state, never in `completed`.

**Architecture:**
- A Postgres **execution ledger** (`tool_executions`, one row per tool call, keyed by an idempotency key) is written *before* the call and finished after it. `tools_node` consults it: finished calls are reused, unfinished reads re-run, unfinished writes pause the workflow at a new `reconcile` node (a human says `retry`, `done <result>` or `skip`).
- Tool calls get a timeout, a transient/permanent classification and bounded retries. A timeout is **never** recorded as a failure for a write: the outcome is *unknown*.
- The lifecycle lives in graph state (`outcome`, `error`), set by deterministic code. `workflow_status` reads it, and "completed" now means every planned step has a non-empty result.
- Schema changes move to Alembic. Checkpoints are written with `durability="sync"`.

**Tech Stack:** LangGraph 1.3 (conditional edges, `interrupt`), SQLAlchemy 2.1 async + psycopg 3, Alembic (new), `langchain-mcp-adapters` 0.3.2, FastAPI, pytest + anyio.

**Spec:** `docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md` (sections 3.2, 3.3, Phase 2 acceptance). Deviations from it are in its "Corrections" box and in the list below.

**Deviations from the roadmap, decided while writing this plan:**
1. Lifecycle stays in graph state now; the stored `workflows.status` column arrives in Phase 4 with leases (D3 unchanged).
2. No `errors.py`; classification is in `autoflow/execution.py`.
3. `prepare_resume` is deleted: the ledger replaces its "rewind and ask again" trick.
4. "Ten concurrent resumes" narrows to: one ledger row per call, a write never runs twice, reads may repeat until Phase 4.

## Global Constraints

- Python 3.12; `init_chat_model(os.environ["LLM_MODEL"])` stays the only way to build the LLM (extra keyword args are fine).
- Async everywhere (db, nodes, graph calls). Alembic is the one sync tool; it runs from the command line and from the test fixture in a worker thread.
- No side effects at import: no table creation, no connections, no MCP servers.
- The graph is built once in `autoflow/graph.py`; every workflow uses its own `thread_id`.
- Tests never call a real LLM; tests use `autoflow_test` and Postgres must be running.
- Comments: one-line non-obvious *why* only. Explain each concept in chat before writing it; write one file at a time (CLAUDE.md).
- Update CLAUDE.md in the same step as each change.
- Only new dependency: `alembic`.
- Baseline before this plan: `uv run pytest -q` → 92 passed; `uv run pyright` → 0 errors. Existing tests keep passing except the ones each task lists as intentionally changed.

## Review Focus

1. **DB write fails after a write tool succeeded** (ledger row left `started`): resume must pause for reconciliation, never re-run the write. Tested in Task 5.
2. **Two identical calls in one batch** (same tool, same args): they are two calls with two keys and both run. Tested in Task 5.
3. **Provider returns an empty `tool_call_id`**: the key must not depend on it. Tested in Task 2.
4. **Tool returns content blocks (a list), not a string**: stored result must round-trip and rebuild an equal `ToolMessage`. Tested in Task 3.
5. **Reply that is only whitespace, or a malformed tool call**: never a completed step. Tested in Task 6.
6. **Reconcile answer that is not `retry` / `skip` / `done ...`** (for example "maybe"): asks again, changes nothing. Tested in Task 5.

---

## File structure

| File | Responsibility |
|---|---|
| `alembic.ini`, `migrations/env.py`, `migrations/versions/0001_baseline.py`, `0002_tool_executions.py` | Schema history; checkpoint tables and `notes` stay out of it |
| `autoflow/db.py` (modify) | `ToolExecution` model, `check_schema()`, no more `create_all` |
| `autoflow/ledger.py` (new) | The only code that reads or writes `tool_executions` |
| `autoflow/execution.py` (new) | Run one tool call: timeout, classification, retries, ledger bookkeeping |
| `autoflow/tools.py` (modify) | `is_safe_to_repeat(tool)` |
| `autoflow/mcp_client.py` (modify) | Detect tools that accept `idempotency_key`, hide it from the LLM |
| `mcp_servers/notes_server.py` (modify) | `save_note` honours `idempotency_key` |
| `autoflow/state.py`, `nodes.py`, `graph.py` (modify) | `outcome`/`error`, guards, `reconcile` node, routing, `run_graph`, status |
| `autoflow/config.py`, `.env.example` (modify) | `TOOL_TIMEOUT_SECONDS`, `LLM_TIMEOUT_SECONDS` |
| `autoflow/api.py`, `main.py` (modify) | Use `run_graph`, show `failed` / `needs reconciliation` |

---

### Task 1: Alembic baseline and schema check

**Files:**
- Create: `alembic.ini`, `migrations/env.py`, `migrations/script.py.mako`, `migrations/versions/0001_baseline.py` (generate with `uv run alembic init migrations`, then edit)
- Modify: `autoflow/db.py`, `tests/conftest.py`, `pyproject.toml` (via `uv add alembic`), `.env.example` (no change expected; confirm), `CLAUDE.md`
- Test: `tests/test_migrations.py`, `tests/test_db.py`

**Interfaces:**
- Produces in `autoflow/db.py`: `class SchemaOutOfDate(Exception)`; `def head_revision() -> str` (newest revision id from the `migrations` folder); `async def check_schema() -> None` (raises `SchemaOutOfDate("Database schema is out of date. Run: uv run alembic upgrade head")` unless `alembic_version` equals `head_revision()`). `init_db(graph)` calls `check_schema()` in place of `Base.metadata.create_all`; it still opens the pool and runs `checkpointer.setup()`.
- Produces in `tests/conftest.py`: the session `database` fixture runs `alembic upgrade head` (via `asyncio.to_thread(command.upgrade, config, "head")`) before `init_db`.
- Produces: `include_object` in `migrations/env.py` that ignores tables present in the database but absent from `Base.metadata` (LangGraph's `checkpoint*` tables, `notes`).

- [ ] **Step 1: Write failing tests** in `tests/test_migrations.py` (sync tests, plain `create_engine` on `DATABASE_URL` with `+psycopg`):
  - `test_models_and_migrations_agree`: after `upgrade head`, `alembic.autogenerate.compare_metadata(MigrationContext.configure(conn, opts={"include_object": include_object}), Base.metadata) == []`.
  - `test_downgrade_one_step_and_back`: `downgrade -1` then `upgrade head` both succeed (wrap in `try/finally` that always ends on `head`).
  - `test_baseline_adopts_an_existing_workflows_table`: drop `alembic_version`, keep `workflows`, run `upgrade head`; no error and the table keeps its rows.
  Add to `tests/test_db.py`: `test_check_schema_names_the_fix_when_behind` (monkeypatch `autoflow.db.head_revision` to return `"zzz"`; expect `SchemaOutOfDate` with "alembic upgrade head" in the message).

- [ ] **Step 2: Run them to verify they fail.** `uv run pytest tests/test_migrations.py tests/test_db.py -q`. Expected: import errors (no alembic, no `SchemaOutOfDate`).

- [ ] **Step 3: `uv add alembic`, run `uv run alembic init migrations`**, set `script_location = %(here)s/migrations` and no hard-coded URL in `alembic.ini`.

- [ ] **Step 4: Edit `migrations/env.py`.** Build a sync engine from `autoflow.config.DATABASE_URL` with `postgresql+psycopg://`; `target_metadata = Base.metadata`; pass `include_object` (`return not (type_ == "table" and reflected and compare_to is None)`). Alembic is sync on purpose: it is a command-line tool, so the "async everywhere" rule doesn't apply.

- [ ] **Step 5: Write `0001_baseline.py`** creating `workflows` (id text pk, request text, created_at timestamptz default now) only if `inspect(bind).has_table("workflows")` is false. This adopts databases created earlier by `create_all`, so nobody has to `alembic stamp`.

- [ ] **Step 6: Implement `head_revision`, `check_schema`, `SchemaOutOfDate`** in `autoflow/db.py` (`ScriptDirectory.from_config(Config(ROOT/"alembic.ini"))` for the head; one `SELECT version_num FROM alembic_version` for the current). Remove `create_all` from `init_db`. In `main.run`, catch `SchemaOutOfDate` next to the `OperationalError` branch: print the exception text, return 1. Update the `database` fixture as specified.

- [ ] **Step 7: Run the whole suite and pyright.** `uv run pytest -q && uv run pyright`. Expected: 92 + new tests pass, 0 errors. Run `uv run alembic upgrade head` once against the dev database `autoflow`.

- [ ] **Step 8: Update CLAUDE.md** (Layout: `alembic.ini`, `migrations/`; Commands: `uv run alembic upgrade head` first, `uv run alembic revision --autogenerate -m ...`; Persistence: schema is Alembic-managed, `init_db` only checks it; Dependencies: alembic).

- [ ] **Step 9: Commit.** `git add alembic.ini migrations autoflow/db.py main.py tests pyproject.toml uv.lock CLAUDE.md && git commit -m "feat: alembic migrations and schema check"`

---

### Task 2: Execution ledger

**Files:**
- Modify: `autoflow/db.py` (add `ToolExecution`)
- Create: `autoflow/ledger.py`, `migrations/versions/0002_tool_executions.py` (generate with `alembic revision --autogenerate`, review by hand)
- Test: `tests/test_ledger.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Produces in `autoflow/db.py`: `class ToolExecution(Base)`, table `tool_executions`: `id` (bigint identity pk), `workflow_id` (text, indexed), `idempotency_key` (text, unique), `step_index` (int), `tool_name` (text), `args_hash` (text), `args` (JSONB), `write` (bool), `status` (text), `attempt` (int, default 1), `result` (JSONB, nullable), `error` (text, nullable), `started_at` (timestamptz, server default now), `finished_at` (timestamptz, nullable). No foreign key to `workflows`: graph tests create threads without workflow rows. Phase 4 adds it.
- Produces in `autoflow/ledger.py` (statuses are module constants, plain strings): `STARTED = "started"`, `SUCCEEDED = "succeeded"`, `FAILED_PERMANENT = "failed_permanent"`, `FAILED_TRANSIENT = "failed_transient"`, `OUTCOME_UNKNOWN = "outcome_unknown"`, `SKIPPED = "skipped"`, `RETRY = "retry_approved"`, then:
  - `def idempotency_key(workflow_id: str, message_id: str, index: int) -> str` (sha256 hex of `f"{workflow_id}:{message_id}:{index}"`).
  - `async def begin(key: str, workflow_id: str, step_index: int, tool_name: str, args: dict, write: bool) -> tuple[ToolExecution, bool]`: `INSERT ... ON CONFLICT (idempotency_key) DO NOTHING`, then returns the row and whether *this call* created it. Committed before returning.
  - `async def restart(key: str) -> None` (status `started`, `attempt + 1`, `finished_at` null).
  - `async def finish(key: str, status: str, result: object | None = None, error: str | None = None) -> None`.
  - `async def unknown_for(workflow_id: str) -> list[ToolExecution]` (rows in `OUTCOME_UNKNOWN`, oldest first).
  - `async def resolve(key: str, decision: str, result: str = "") -> None`: `"retry"` → `RETRY`; `"done"` → `SUCCEEDED` with `result` stored; `"skip"` → `SKIPPED`. Any other decision raises `ValueError`.
  - `def next_action(row: ToolExecution, created: bool, safe: bool) -> Literal["run", "reuse", "reconcile"]`: created → run; `SUCCEEDED`, `FAILED_PERMANENT`, `SKIPPED` → reuse; `RETRY` → run; `STARTED` / `OUTCOME_UNKNOWN` / `FAILED_TRANSIENT` → run if `safe`, else reconcile.

- [ ] **Step 1: Write failing tests** in `tests/test_ledger.py` (anyio, `database` fixture, autouse `TRUNCATE tool_executions`):
  - `test_key_is_stable_and_ignores_the_provider_call_id`: same inputs → same key; different `index` → different key; different workflow → different key; the signature has no call-id parameter.
  - `test_begin_creates_once`: two `begin` calls with one key → `(row, True)` then `(row, False)`; one row in the table.
  - `test_concurrent_begin_creates_exactly_one`: `asyncio.gather` of 10 `begin` calls on one key → exactly one `True`.
  - `test_finish_stores_a_list_result_as_json`: `finish(key, SUCCEEDED, result=[{"type": "text", "text": "hi"}])`; re-read: equal.
  - `test_resolve_maps_decisions`: `retry` → `RETRY`; `done` with "ok" → `SUCCEEDED`, result "ok"; `skip` → `SKIPPED`; `"maybe"` raises `ValueError`.
  - `test_next_action_table`: parametrized over (status, created, safe) → expected action, covering every row of the rule above, including `STARTED` + `safe=False` → `"reconcile"` and `STARTED` + `safe=True` → `"run"`.
  - `test_restart_increments_attempt`.

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/test_ledger.py -q`. Expected: import error.

- [ ] **Step 3: Add `ToolExecution` to `autoflow/db.py`; generate and review `0002_tool_executions.py`** (`uv run alembic revision --autogenerate -m tool_executions`; check it creates only `tool_executions` and its two indexes, with a working `downgrade`).

- [ ] **Step 4: Implement `autoflow/ledger.py`** as specified. `begin` uses `sqlalchemy.dialects.postgresql.insert(...).on_conflict_do_nothing(index_elements=["idempotency_key"]).returning(ToolExecution.id)`; a returned id means created, otherwise select the existing row. Each function opens its own `AsyncSession(engine)` and commits, so a row is durable before the tool is called.

- [ ] **Step 5: Run tests, full suite, pyright.** Expected: all pass, 0 errors (`uv run alembic upgrade head` is applied by the fixture).

- [ ] **Step 6: Update CLAUDE.md** (Layout; a "Execution ledger" paragraph: table, statuses, `next_action` rule, "no FK until Phase 4").

- [ ] **Step 7: Commit.** `git commit -m "feat: execution ledger for tool calls"`

---

### Task 3: Run one tool call safely (timeout, classification, retries)

**Files:**
- Create: `autoflow/execution.py`
- Modify: `autoflow/config.py`, `.env.example`, `autoflow/tools.py`, `autoflow/mcp_client.py`, `tests/conftest.py`
- Test: `tests/test_execution.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes from Task 2: `ledger.finish`, status constants.
- Produces in `autoflow/config.py`: `TOOL_TIMEOUT_SECONDS: float = float(os.getenv("TOOL_TIMEOUT_SECONDS", "30"))`, `LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))`; `llm = init_chat_model(os.environ["LLM_MODEL"], timeout=LLM_TIMEOUT_SECONDS)`. Both variables added to `.env.example`.
- Produces in `autoflow/mcp_client.py`: module-level `idempotent: set[str]`, cleared in `close_tools`. In `connect_tools`, for each loaded tool whose `args_schema` is a dict with an `idempotency_key` property: add its name to `idempotent` and replace `tool.args_schema` with a copy of the schema without that property (the LLM never sees or fills it).
- Produces in `autoflow/tools.py`: `def is_safe_to_repeat(tool: BaseTool) -> bool` = read-only, or its name is in `mcp_client.idempotent` (read at call time).
- Produces in `autoflow/execution.py`:
  - module constants `TOOL_MAX_ATTEMPTS = 3`, `BACKOFF_BASE = 0.5` (tests monkeypatch both and `TOOL_TIMEOUT_SECONDS`).
  - `def classify(exc: BaseException) -> Literal["transient", "permanent"]`: transient for `TimeoutError`, `ConnectionError`, `OSError`, `anyio.ClosedResourceError`, `anyio.BrokenResourceError`, and `McpError` whose `error.code` is `408` or `-32000`; everything else (including `ToolException`, `RuntimeError`, validation errors) is permanent. Confirm the `McpError` codes in the spike of Step 3.
  - `@dataclass class CallResult: status: str; message: ToolMessage`.
  - `async def execute_call(tool: BaseTool, call: ToolCall, key: str, safe: bool) -> CallResult`: injects `idempotency_key=key` into the args when `tool.name in mcp_client.idempotent`; wraps `tool.ainvoke(call)` in `asyncio.timeout(TOOL_TIMEOUT_SECONDS)`; tries up to `TOOL_MAX_ATTEMPTS` when `safe` (once otherwise) with `BACKOFF_BASE * 2**attempt` plus up to 50% random jitter between tries; records the outcome with `ledger.finish`. Outcomes: success → `SUCCEEDED` (the result is the message content, stored as-is); a returned `ToolMessage` with `status == "error"` or a permanent exception → `FAILED_PERMANENT`; a transient exception → after the last attempt `FAILED_TRANSIENT` if `safe`, else `OUTCOME_UNKNOWN`. The returned message is an error `ToolMessage` ("Tool failed: …") for every non-success; for `OUTCOME_UNKNOWN` its text says the result is unknown.
  - `def stored_message(row: ToolExecution, call: ToolCall) -> ToolMessage`: rebuilds the message from a finished row (`SUCCEEDED` → stored content; `FAILED_PERMANENT` → error message from `row.error`; `SKIPPED` → error message "Skipped by the reviewer; this action was not done.").
- Produces in `tests/conftest.py`: fixture `ledger_tools(monkeypatch, database)` (async) that truncates `tool_executions` and swaps `mcp_client.tools` for: `lookup` (read-only), `save` (write, appends to a `calls` list), `slow_save` (write; appends to `calls`, then sleeps 5 s), `flaky_lookup` (read-only; raises `ConnectionError` on its first N calls, N set by the test), `save_once(text, idempotency_key)` (write; appends to `calls` only for a key not seen before; name added to `mcp_client.idempotent`), `rich` (read-only; returns a content-block list). Returns the shared `calls` list and a control object for N.

- [ ] **Step 1: Write failing tests** in `tests/test_execution.py` (tool timeout monkeypatched to 0.05 s, `BACKOFF_BASE` to 0.001):
  - `test_classify`: parametrized (`TimeoutError`, `ConnectionError`, `McpError` 408 → transient; `RuntimeError`, `ValueError`, `ToolException` → permanent).
  - `test_success_is_recorded_and_returned`: `lookup` → status `SUCCEEDED`, row stored, message content "found a".
  - `test_content_blocks_round_trip`: `rich` result stored; `stored_message(row, call).content` equals the original list.
  - `test_transient_read_is_retried_then_succeeds`: `flaky_lookup` failing twice, succeeds on the third attempt; row `attempt` unchanged by `execute_call` itself, outcome `SUCCEEDED`, three invocations.
  - `test_transient_read_that_never_recovers_is_failed_transient`: three attempts, status `FAILED_TRANSIENT`, error message returned.
  - `test_permanent_error_is_not_retried`: a tool raising `RuntimeError`, one invocation, `FAILED_PERMANENT`.
  - `test_timeout_after_write_side_effect_is_outcome_unknown`: `slow_save`: `calls` has the write, status is `OUTCOME_UNKNOWN` (never `FAILED_*`), exactly one invocation (no retry), message says the result is unknown.
  - `test_timeout_of_idempotent_write_is_retried_with_the_same_key`: `save_once` made slow on first call only; second attempt carries the same `idempotency_key`; `calls` has one entry.
  - `test_idempotency_key_is_injected_only_for_tools_that_accept_it`: `save` receives no `idempotency_key` arg; `save_once` does.
  - `test_is_safe_to_repeat`: read-only → True; plain write → False; `save_once` → True.
  - `test_llm_has_a_request_timeout`: `autoflow.config.llm.request_timeout == LLM_TIMEOUT_SECONDS` (Groq exposes `timeout` under that name).

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/test_execution.py -q`. Expected: import errors.

- [ ] **Step 3: Spike, then implement.** Before writing `classify`, confirm two facts with a throwaway script or test against the real notes server (`tests/test_tools.py` already starts it): (a) `read_note(999)` surfaces as a `ToolMessage` with `status="error"` or as a `ToolException`; (b) the `McpError` code values for a closed connection and a request timeout. Write the result as a one-line comment next to `classify`, and implement `autoflow/execution.py`, the config, `is_safe_to_repeat` and the `idempotent` handling as specified.

- [ ] **Step 4: Run tests, full suite, pyright.** Expected: all pass, 0 errors.

- [ ] **Step 5: Update CLAUDE.md** (config vars; "Tool execution" paragraph with the outcome table: success / permanent / transient / unknown; `idempotency_key` convention for MCP servers: an optional argument named exactly that, hidden from the LLM).

- [ ] **Step 6: Commit.** `git commit -m "feat: tool calls run with timeout, classification and bounded retries"`

---

### Task 4: Notes server honours the idempotency key

**Files:**
- Modify: `mcp_servers/notes_server.py`
- Test: `tests/test_notes_server.py`, `tests/test_tools.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes from Task 3: `mcp_client.idempotent`, hidden-schema behaviour.
- Produces: `save_note(title: str, body: str, idempotency_key: str | None = None) -> dict`. With a key already used it returns the earlier `{"id": ...}` and creates nothing. The `notes` table gets a nullable unique column `idempotency_key`; `create_tables()` adds it for databases that already have the table (`ALTER TABLE notes ADD COLUMN IF NOT EXISTS idempotency_key text` plus `CREATE UNIQUE INDEX IF NOT EXISTS`). The notes server stays standalone and does not use Alembic.

- [ ] **Step 1: Write failing tests.**
  - `tests/test_notes_server.py::test_same_key_saves_one_note`: two `save_note("t", "b", idempotency_key="k1")` calls → same id, one row; a different key → a second row; no key → always a new row.
  - `tests/test_notes_server.py::test_create_tables_upgrades_an_existing_notes_table`: drop the column, call `create_tables()`, column exists again.
  - `tests/test_tools.py::test_connect_hides_the_idempotency_key_from_the_llm`: after `connect_tools(notes_config)`: `"save_note" in mcp_client.idempotent`; `"idempotency_key"` not in `find_tool("save_note").args_schema["properties"]`; `read_note` not in `idempotent`.
  - `tests/test_tools.py::test_same_key_through_the_real_server_saves_once`: `ainvoke` of `save_note` twice with the same injected key via `execute_call` or direct args → one row.

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/test_notes_server.py tests/test_tools.py -q`.

- [ ] **Step 3: Implement** the column, `create_tables()` additions and key handling (`INSERT ... ON CONFLICT (idempotency_key) DO NOTHING RETURNING id`, else select by key).

- [ ] **Step 4: Run the suite and pyright.** Expected: all pass, 0 errors.

- [ ] **Step 5: Update CLAUDE.md** (notes server tools: `save_note` is idempotent by key).

- [ ] **Step 6: Commit.** `git commit -m "feat: notes server saves idempotently"`

---

### Task 5: `tools_node` on the ledger, and the `reconcile` node

**Files:**
- Modify: `autoflow/nodes.py`, `autoflow/graph.py`, `autoflow/state.py`, `autoflow/api.py`, `main.py`
- Modify: `tests/conftest.py` (`crash_once` builds on `ledger_tools`), `tests/test_graph.py`, `tests/test_api.py`, `tests/test_main.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: Task 2 (`begin`, `restart`, `next_action`, `unknown_for`, `resolve`, `idempotency_key`), Task 3 (`execute_call`, `stored_message`, `is_safe_to_repeat`).
- Produces in `autoflow/state.py`: `WorkflowState.outcome: Literal["", "failed", "needs_reconciliation"] = ""` and `WorkflowState.error: str = ""`.
- Produces in `autoflow/nodes.py`:
  - `async def tools_node(state: WorkflowState, config: RunnableConfig) -> dict`: for each unanswered call, in order: unknown tool → error message (unchanged); else `key = idempotency_key(thread_id, ai_message.id, index_in_message)`, `row, created = await begin(...)` with `write = not is_read_only(tool)`, `action = next_action(row, created, is_safe_to_repeat(tool))`. `reuse` → `stored_message`. `run` → `restart` first when the row already existed, then `execute_call`. `reconcile` → `ledger.finish(key, OUTCOME_UNKNOWN)`. After any call that ends `OUTCOME_UNKNOWN`, stop and return `{"messages": done_so_far, "outcome": "needs_reconciliation", "error": "<tool> may or may not have run"}`.
  - `async def reconcile_node(state: WorkflowState, config: RunnableConfig) -> dict`: loads `ledger.unknown_for(thread_id)`; loops on `interrupt({"kind": "reconcile", "calls": [{"tool": ..., "args": ...}]})` until the answer is `retry`, `skip` or `done <text>` (case-insensitive; anything else asks again and changes nothing); applies `ledger.resolve` to every unknown row; returns `{"outcome": "", "error": ""}`.
  - `def route_after_tools(state: WorkflowState) -> str`: `"reconcile"` if `outcome == "needs_reconciliation"`, else `"execute"`.
- Produces in `autoflow/graph.py`: node `reconcile`; `tools` gets conditional edges `["execute", "reconcile"]`; `reconcile → tools`; `prepare_resume` deleted. `workflow_status` returns `"needs reconciliation"` when the pending interrupt has `kind == "reconcile"`.
- API: `claim` accepts a tuple of wanted statuses; `/answer` accepts `"awaiting approval"` or `"needs reconciliation"`. `/resume` no longer calls `prepare_resume`. CLI `show_pending` prints the unknown calls for `kind == "reconcile"` and the prompt "retry / skip / done <what the result was>".

- [ ] **Step 1: Write failing tests** in `tests/test_graph.py` (use `ledger_tools` in place of `fake_tools` for these; keep helpers `tc`, `calls`, `approved`):
  - `test_crash_after_a_write_does_not_rerun_it_on_resume`: batch `[save, crash]`; `Crash` kills the run; resume (`ainvoke(None, config)`): `calls == [("save", ...)]` still one entry; the `save` row was reused; workflow completes.
  - `test_write_left_started_pauses_for_reconciliation_on_resume`: simulate "DB failed after the write succeeded" by monkeypatching `ledger.finish` to raise once for `save`; resume → status `"needs reconciliation"`, `calls` has exactly one entry, pending interrupt `kind == "reconcile"`.
  - `test_reconcile_done_uses_the_given_result_and_never_calls_the_tool`: answer `"done saved as note 7"` → the next LLM prompt contains "saved as note 7"; `calls` unchanged; workflow completes.
  - `test_reconcile_skip_tells_the_llm_it_was_not_done`.
  - `test_reconcile_retry_runs_the_write_once_more`: `calls` has two entries.
  - `test_reconcile_asks_again_on_a_bad_answer`: answer `"maybe"` → still `"needs reconciliation"`, `calls` unchanged, rows unchanged.
  - `test_timeout_after_write_stops_for_reconciliation`: `slow_save` → status `"needs reconciliation"`, never `"failed"`; one write.
  - `test_idempotent_write_that_times_out_is_retried_and_saved_once`: `save_once`: `calls` has one entry, workflow completes.
  - `test_two_identical_calls_in_one_batch_both_run`: two `save` calls with the same args and different ids → `calls` has two entries, two rows.
  - `test_empty_provider_call_ids_still_get_distinct_keys`: two calls with `id=""` → two rows.
  - `test_read_only_batch_interrupted_midway_resumes_without_asking` (replaces the existing read-only test, same assertions).
  Update in `tests/test_api.py`: replace `test_resume_after_an_interrupted_write_asks_for_approval_again` with `test_resume_after_an_interrupted_write_asks_for_reconciliation` (status `"needs reconciliation"`, `pending.kind == "reconcile"`, answering `"skip"` completes). Update in `tests/test_main.py`: replace `test_open_after_an_interrupted_write_asks_before_running_it_again` with a CLI version (the prompt text mentions the tool; answering `skip` finishes). Delete `test_prepare_resume_leaves_other_stops_alone` and the two existing `prepare_resume` write tests (superseded above).

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/test_graph.py -q`. Expected: the new tests fail; unchanged ones still pass.

- [ ] **Step 3: Implement** the state fields, `tools_node`, `reconcile_node`, `route_after_tools`, graph wiring and `workflow_status`; remove `prepare_resume` and its two callers (`api.run`, `main.drive`); update `claim` and `show_pending`.

- [ ] **Step 4: Run the full suite and pyright.** Expected: all pass, 0 errors. The only existing tests whose assertions changed are the ones named in Step 1.

- [ ] **Step 5: Update CLAUDE.md** (Graph section: the `reconcile` node and its answer grammar; Persistence: delete the `prepare_resume` paragraph and replace "at-least-once, never silent for writes" with the ledger rule; statuses list gains `needs reconciliation`; Testing: `ledger_tools`).

- [ ] **Step 6: Commit.** `git commit -m "feat: tools run through the execution ledger; reconcile unknown writes"`

---

### Task 6: Explicit failure outcomes and degenerate-result guards

**Files:**
- Modify: `autoflow/nodes.py`, `autoflow/graph.py`, `autoflow/prompts.py`, `autoflow/api.py`, `main.py`, `tests/conftest.py`
- Test: `tests/test_graph.py`, `tests/test_api.py`, `tests/test_main.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Produces in `autoflow/nodes.py`: `MAX_PLAN_STEPS = 10`; `def is_permanent(exc: Exception) -> bool` (integer `status_code` in 400–499 and not transient); `def fail(message: str) -> dict` (returns `{"outcome": "failed", "error": message}`); `def route_after_plan(state: WorkflowState) -> str` (`END` if failed, else `"approve_plan"`).
- Behaviour:
  - `plan_node`: a `None` plan still raises `ValueError` (resumable, as today). An empty plan or more than `MAX_PLAN_STEPS` steps → `fail(...)` before approval is asked. A permanent LLM error → `fail(f"LLM request rejected (HTTP {code})")`; a transient error is re-raised so `RetryPolicy` retries it.
  - `execute_node`: same permanent-error handling. A final reply whose `text.strip()` is empty → `fail("Step N produced an empty result")`. A reply with `invalid_tool_calls` and no valid `tool_calls`, below the round cap → append the reply plus `HumanMessage(MALFORMED_PROMPT)` and count a tool round (the model gets to repair its call); at the cap it fails like an empty result.
  - `route_after_execute`: `outcome == "failed"` → `END`; a step in progress (`state.messages` non-empty) → `"execute"` (currently this works only by accident when later steps remain).
  - `workflow_status` order: not found → interrupts (`reconcile` → `"needs reconciliation"`, else `"awaiting approval"`) → `next` → `"stopped"` → `outcome == "failed"` → `"failed"` → `decision == "reject"` → `"rejected"` → `len(plan) > 0 and len(results) == len(plan)` → `"completed"` → anything else `"failed"`.
- Produces in `autoflow/prompts.py`: `MALFORMED_PROMPT` ("Your last tool call was malformed. Call the tool again with valid JSON arguments.").
- API/CLI: `WorkflowOut.error` falls back to the state's `error`; the CLI prints `Workflow failed: <error>`; `/resume` on a `failed` workflow stays 409 (it is not `stopped`).

- [ ] **Step 1: Write failing tests:**
  - `test_graph.py::test_empty_plan_fails_before_asking_for_approval` (replaces `test_empty_plan_approved_ends`): status `"failed"`, `error` mentions "empty", no interrupt.
  - `test_plan_over_the_step_limit_fails`: 11 steps → `"failed"`.
  - `test_client_error_fails_the_workflow_without_retrying` (replaces `test_client_error_is_not_retried`): `HttpError(401)` on the planner → status `"failed"`, `error` contains "401", `fake.attempts == 1`, no exception raised.
  - `test_client_error_during_execution_fails_the_workflow`.
  - `test_server_error_that_exhausts_retries_is_still_resumable`: unchanged behaviour, asserts `"stopped"`.
  - `test_whitespace_reply_fails_the_step_instead_of_completing`: `AIMessage("   ")` → `"failed"`, results shorter than plan.
  - `test_malformed_tool_call_gets_a_repair_round`: first reply `AIMessage(content="", invalid_tool_calls=[{"name": "save", "args": "{bad", "id": "1", "error": "bad json", "type": "invalid_tool_call"}])`, second a normal answer → completes; the second LLM prompt contains `MALFORMED_PROMPT`; and a variant where every reply is malformed → `"failed"` at the round cap.
  - `test_status_is_failed_for_a_finished_graph_with_missing_results`: build a `StateSnapshot` by hand (`values={"request": "x", "plan": ["a", "b"], "results": ["r"], "decision": "approve"}`, `next=()`, `interrupts=()`) → `"failed"`.
  - `test_api.py::test_failed_workflow_reports_error_and_cannot_be_resumed`: 200 with status `failed` and `error` set; `/resume` → 409.
  - `test_main.py::test_failed_workflow_prints_the_reason`.

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/test_graph.py tests/test_api.py tests/test_main.py -q`.

- [ ] **Step 3: Implement** the guards, routing, status order and prompt as specified; add `route_after_plan` as a conditional edge from `plan` to `["approve_plan", END]`.

- [ ] **Step 4: Run the full suite and pyright.** Expected: all pass, 0 errors.

- [ ] **Step 5: Update CLAUDE.md** (Graph: outcomes and guards; status list now: not found / awaiting approval / needs reconciliation / stopped / failed / rejected / completed, with the definition of each; "completed" rule).

- [ ] **Step 6: Commit.** `git commit -m "feat: explicit failed outcome and guards against empty or malformed results"`

---

### Task 7: Durable checkpoints on every run, and the Phase 2 acceptance run

**Files:**
- Modify: `autoflow/graph.py` (add `run_graph`), `autoflow/api.py`, `main.py`
- Test: `tests/test_graph.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Produces in `autoflow/graph.py`: `async def run_graph(graph: CompiledStateGraph, payload: WorkflowState | Command | None, config: RunnableConfig) -> dict` that returns `await graph.ainvoke(payload, config, durability="sync")`. `api.run` and the three `graph.ainvoke` calls in `main.drive` use it. (Durability is a per-call argument; LangGraph's default is `"async"`, which can lose the last checkpoint in a crash.)

- [ ] **Step 1: Write the failing test** `test_run_graph_asks_for_synchronous_checkpoints`: a stub object with an `ainvoke(payload, config, **kwargs)` recording its kwargs; `run_graph(stub, None, config)` → `kwargs == {"durability": "sync"}`. And `test_run_graph_runs_a_real_graph`: start and approve a workflow through `run_graph` on the `graph` fixture.

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/test_graph.py -q -k run_graph`.

- [ ] **Step 3: Implement `run_graph`** and switch the four call sites.

- [ ] **Step 4: Acceptance run.** `uv run pytest -q && uv run pyright`. Then walk the roadmap's Phase 2 acceptance list and write the result per item (test name, pass/fail) in your report:
  - crash between tool success and checkpoint → no second call (Task 5 tests 1 and 2);
  - timeout after a write → `outcome_unknown`, never failed; idempotent write once; non-idempotent → reconciliation (Task 3 and 5 tests);
  - transient error retried with growing delays, permanent not retried, both recorded (Task 3);
  - LLM 401 → `failed`; 503 exhausted → resumable (Task 6);
  - empty reply, malformed tool call, empty plan never `completed` (Task 6);
  - concurrent `begin` on one key → one creation (Task 2); reads may repeat until Phase 4 (stated, not tested);
  - existing tests: all 92 pass except those listed as intentionally changed in Tasks 5 and 6.

- [ ] **Step 5: Live check.** With the real Groq key: `uv run alembic upgrade head`, `uv run python main.py`, request "Save a note titled demo with body hello", approve the plan and the write, confirm one row in `tool_executions` (`psql autoflow -c "select tool_name,status,attempt from tool_executions"`) and one note. Report what was observed; if the key or network is unavailable, say the live check was not run.

- [ ] **Step 6: Update CLAUDE.md**: mark "Upgrade phase 2 ✅" in the Phases list and point at the roadmap doc (the old "6 tests and logging" line is replaced by roadmap phases 3 to 6); add the "Known limits" lines: reads can repeat on concurrent resume until Phase 4 leases; ledger writes commit separately from checkpoints, so a DB outage between the two leaves a `started` row that the next resume treats as unknown.

- [ ] **Step 7: Commit.** `git commit -m "feat: synchronous checkpoints; phase 2 acceptance"`

---

## Self-review

- **Spec coverage:** ledger and idempotency key (T2); timeout, transient/permanent/unknown, bounded retries (T3); idempotent write (T4); crash-after-write, reconciliation, timeout-after-success (T5); `failed` vs `stopped`, degenerate results (T6); `durability="sync"`, Alembic, acceptance (T1, T7). Not in this phase by design: stored status column, leases, approvals binding, auth, logging.
- **Type consistency:** `begin` returns `tuple[ToolExecution, bool]` and `next_action` takes `(row, created, safe)` in T2, T3 and T5; `execute_call(tool, call, key, safe) -> CallResult` in T3 and T5; `outcome` values `""`, `"failed"`, `"needs_reconciliation"` in T5 and T6; status strings from `workflow_status` match the list in T6.
- **Open risks:** the `McpError` codes and the shape of a server-reported tool error are confirmed in T3 Step 3 before `classify` is written; the groq `timeout` alias is confirmed by `test_llm_has_a_request_timeout`; the `alembic` baseline against the existing dev database is covered by `test_baseline_adopts_an_existing_workflows_table`.
