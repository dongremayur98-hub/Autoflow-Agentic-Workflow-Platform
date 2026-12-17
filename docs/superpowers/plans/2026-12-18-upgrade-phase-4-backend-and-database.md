# Upgrade Phase 4: Backend and Database — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two or more processes can run Autoflow against one database without running a workflow twice, a crashed worker's work is picked up by another, and the API answers `202` and lets clients poll instead of holding a request open for the whole run.

**Architecture:**
- The `workflows` row becomes the coordination point. It stores the lifecycle `status`, a `resume_value`, and a lease (`lease_owner`, `lease_expires_at`, `run_attempt`). Every change is one compare-and-set `UPDATE ... WHERE status = ANY(:allowed)`; zero rows updated means refused.
- A worker claims one runnable workflow (`queued`, or `running` with an expired lease) with `FOR UPDATE SKIP LOCKED`, heartbeats while it runs, and projects the graph's derived status back into the row when the run pauses or ends. `run_attempt` is a fencing token: ledger, approval and status writes check it, so a worker that lost its lease cannot write.
- A new `service.py` holds the shared run/decide/resume/cancel logic; the API, the worker and the CLI call it. The API stops running the graph: it enqueues and returns.

**Tech Stack:** SQLAlchemy 2 async + Alembic, LangGraph (`build_graph(checkpointer)` factory), FastAPI routers and exception handlers. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md` (sections 3.2, 3.6, 4, "Phase 4: Backend and database", and the Phase 4 carry-over list). Decisions D1 (worker + `202` polling) and D3 (stored status) are already made by the user. Deviations are listed next.

**Deviations from the roadmap (my calls, decided while writing this plan):**
1. **Status names stay as they are** (`awaiting approval`, `needs reconciliation`, `stopped`, ...) so the CLI and clients don't change vocabulary. New values: `queued`, `running`, `cancelled`. `stopped` is the roadmap's `interrupted`. The existing derived `workflow_status(snapshot)` is kept: it is the *projection function* the worker uses to fill the column.
2. **FK `tool_executions.workflow_id -> workflows.id` is not added.** Graph tests run threads that have no `workflows` row; the FK would force a row into about 90 tests for no behaviour gain, because the worker path always has a row. Everything else in the carry-over list for Phase 4 is done: timestamptz, CAS `restart`, blocking `head_revision`, the `graph` shadow.
3. **`cancel` works only when the workflow is not `running`** (409 otherwise). Cancelling a live run needs a cooperative stop signal; that is not built here.
4. **Resume of a lost decision stays on `POST .../resume`.** An approval decided in one transaction and enqueued in another can leave "decided but not queued" after a crash; `/resume` finishes it, as in phase 3. No automatic sweep for it.
5. **A graceful worker shutdown does not release its lease.** The workflow is picked up when the lease expires (at most `LEASE_TTL_SECONDS`). Same path as a crash, so there is one recovery path to test.
6. **Existing workflow rows are backfilled `stopped`.** Their true status needs the checkpoint, which SQL can't read. `POST .../resume` (or `main.py open`) re-derives it.
7. **Offset pagination** (`limit`, `offset`), not keyset. **`?wait=` polls the table** every 0.2s, no LISTEN/NOTIFY.
8. **Known limit to record in CLAUDE.md:** the fence covers our tables only. LangGraph's own checkpoint writes by a zombie worker are not fenced; the ledger and the heartbeat cancel are what protect a zombie's tool calls.

## Global Constraints

- Python 3.12; the LLM is only built with `init_chat_model(os.environ["LLM_MODEL"], ...)`.
- Async everywhere (db, nodes, graph calls, endpoints, the worker). Alembic stays the one sync tool.
- No side effects at import: no tables, connections, MCP servers, worker tasks or `input()` loops.
- Schema changes only through Alembic: one new revision `0006_workflow_lifecycle`; models live in `autoflow/models.py`; `tests/test_migrations.py` must still pass (no drift).
- Every status change is `UPDATE ... WHERE id = :id AND status = ANY(:allowed_from)`; zero rows means refused (roadmap 3.2).
- Every ledger, approval and status write made by a run checks the fencing token (roadmap 3.6).
- Error body for every non-2xx API response: `{"code", "message", "request_id"}`; never raw exception text (roadmap Phase 4 steps).
- No new dependencies. Tests never call a real LLM; Postgres and `autoflow_test` must be running.
- Comments: one line, a non-obvious *why* only. Explain each concept in chat before writing it; write one file at a time (CLAUDE.md). Update CLAUDE.md in the same task as each change; keep `.env.example` in sync.
- New config in `autoflow/config.py`, all read at call time where tests patch them: `DB_POOL_SIZE` (5), `LEASE_TTL_SECONDS` (60, heartbeat every third of it), `WORKER_POLL_SECONDS` (1), `WORKER_CONCURRENCY` (2), `RUN_EMBEDDED_WORKER` (`1`: the API process also runs a worker).
- Baseline: branch `phase-3-security` has 397 tests passing and pyright clean. Task 1 records the count; existing tests change only where a task lists the change.

## Review Focus

1. **A worker dies after a write tool ran but before the checkpoint.** The next worker must not run the write again (Task 12 acceptance, built on the ledger).
2. **The heartbeat fails mid-run (lease lost).** The run is cancelled, nothing is written by it afterwards, and the new owner's run is the only one that finishes (Task 7).
3. **Cancel and claim race for one `queued` workflow.** Exactly one wins; never a cancelled workflow that also runs (Task 4).
4. **Same `Idempotency-Key` with a different body, or from a different actor.** Different body: 409. Different actor: an independent workflow (Task 9).
5. **An exception whose text contains a secret** (provider error, DB error) never appears in an API response, `error` field or audit row (Task 7 and Task 9).

---

## File structure

| File | Responsibility |
|---|---|
| `autoflow/models.py` (new) | All SQLAlchemy models, `Base`, `include_in_migrations`, `Timestamp` type |
| `autoflow/db.py` (modify) | Engine, psycopg pool, `session()`, `init_db`, schema check |
| `autoflow/workflows.py` (new) | The `workflows` table: create, get, list, enqueue, cancel, leases (`claim_next`, `claim`, `heartbeat`, `finish`, `check_fence`) |
| `autoflow/service.py` (new) | `run_claimed`, `run_now`, `decide_approval`, `answer_reconcile`, `resume`, `cancel`, `ServiceError` |
| `autoflow/worker.py` (new) | `run_once`, `run_forever`, `python -m autoflow.worker` |
| `autoflow/api/` (new package, replaces `api.py`) | `__init__.py` (`app`, lifespan, error handlers), `deps.py` (auth, visibility), `schemas.py`, `routes.py` |
| `migrations/versions/0006_workflow_lifecycle.py` (new) | Lifecycle columns, timestamptz |
| `autoflow/graph.py`, `nodes.py`, `ledger.py`, `approvals.py`, `main.py` (modify) | Factory, fence plumbing, CAS `restart`, CLI on the service |
| `tests/` | `test_workflows.py`, `test_leases.py`, `test_fencing.py`, `test_service.py`, `test_worker.py`, `test_phase4_acceptance.py` (new); `test_api.py`, `test_main.py`, `test_db.py`, `test_migrations.py`, `conftest.py`, `helpers.py` (modify) |

---

### Task 1: Models split, one session helper, pool budget

**Concept (explain first):** one place decides commit and rollback. Today 15 call sites open `AsyncSession(engine)` and commit by hand; a forgotten commit or rollback is a silent bug. Also: why two pools exist (LangGraph's saver needs psycopg autocommit connections; our tables use SQLAlchemy) and what that costs per process.

**Files:**
- Create: `autoflow/models.py`
- Modify: `autoflow/db.py`, `autoflow/auth.py`, `autoflow/audit.py`, `autoflow/approvals.py`, `autoflow/ledger.py`, `autoflow/execution.py`, `autoflow/nodes.py`, `autoflow/config.py`, `migrations/env.py`, `.env.example`, `CLAUDE.md`, and the test files that import models (`from autoflow.db import ToolExecution/Approval/Base/...` becomes `from autoflow.models import ...`)
- Test: `tests/test_db.py`

**Interfaces:**
- Produces: `models.Base`, `models.Actor`, `Workflow`, `ToolExecution`, `AuditEvent`, `Approval`, `include_in_migrations` (moved unchanged); `db.session() -> AsyncIterator[AsyncSession]` (async context manager: `expire_on_commit=False`, commits on normal exit, rolls back and re-raises on exception); `config.DB_POOL_SIZE: int`.

- [ ] **Step 1: Record the baseline.** Run `uv run pytest -q` and `uv run pyright`; put the pass count in this task's commit message.
- [ ] **Step 2: Failing tests in `tests/test_db.py`:** `test_session_commits_on_success` (insert an `Actor` row inside `async with session()`, read it back with a new session); `test_session_rolls_back_on_error` (insert, raise `RuntimeError` inside the block, assert the row is absent and the error propagates); `test_pools_use_the_configured_size` (`engine.pool.size() == DB_POOL_SIZE` and `pool.max_size == DB_POOL_SIZE`).
- [ ] **Step 3: Run them; expect** `ImportError` for `session` / `DB_POOL_SIZE`.
- [ ] **Step 4: Move every model, `Base` and `include_in_migrations` into `autoflow/models.py`** unchanged; update all imports (grep `from autoflow.db import` for model names). `db.py` keeps `engine`, `pool`, `SchemaOutOfDate`, `head_revision`, `check_schema`, `init_db`, `close_db`; `add_workflow/get_workflow/list_workflows` stay for now.
- [ ] **Step 5: Implement `db.session()` and replace every `AsyncSession(engine...)` block** in `auth.py`, `audit.py`, `approvals.py`, `ledger.py`, `db.py` with it, deleting the manual `await session.commit()` calls. A function that returns a value after committing still returns it after the `with` block exits (ledger `begin` keeps "row durable before the tool runs").
- [ ] **Step 6: Pool budget.** `config.DB_POOL_SIZE` (env, default 5); `create_async_engine(..., pool_size=DB_POOL_SIZE, max_overflow=0)`; `AsyncConnectionPool(..., min_size=1, max_size=DB_POOL_SIZE)`. In `check_schema`, call `head_revision` through `asyncio.to_thread` (it reads files). CLAUDE.md "Connection strategy": two pools, at most `2 * DB_POOL_SIZE` connections per process, multiply by processes, stay under Postgres `max_connections`.
- [ ] **Step 7: Run the full suite and pyright.** Expected: baseline count + 3, 0 pyright errors.
- [ ] **Step 8: Commit** `refactor: models module, one session helper, pool budget`.

---

### Task 2: `build_graph(checkpointer)` factory

**Concept (explain first):** today `init_db` mutates a module-level compiled graph (`graph.checkpointer = ...`). A factory makes the dependency explicit: whoever has a checkpointer builds a graph, and a worker, the API and a test can each hold their own.

**Files:**
- Modify: `autoflow/graph.py`, `autoflow/db.py`, `main.py`, `autoflow/api.py`, `tests/conftest.py`, `tests/helpers.py`, `tests/test_db.py`, `tests/test_main.py`, `CLAUDE.md`
- Test: `tests/test_db.py`

**Interfaces:**
- Produces: `graph.build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph` (`builder.compile(checkpointer=checkpointer)`); `db.init_db() -> AsyncPostgresSaver` (no argument; opens the pool, runs `setup()`, checks the schema, returns the saver); `graph.run_graph(graph, payload, config)` (no module-level `graph` remains to shadow). The module-level `graph` is removed; `builder`, `config_for`, `workflow_status` stay.
- Test infrastructure: the session `database` fixture yields the saver; a new session fixture `app_graph(database)` returns `build_graph(saver)` and also stores it in `tests.helpers.app_graph`; `answer_pending(..., graph=None)` uses `helpers.app_graph` when `graph` is `None`.

- [ ] **Step 1: Failing test `test_build_graph_uses_the_given_checkpointer`** in `tests/test_db.py`: `build_graph(InMemorySaver()).checkpointer` is that saver; `build_graph().checkpointer is None`; two calls return different objects.
- [ ] **Step 2: Run it; expect** `ImportError: build_graph`.
- [ ] **Step 3: Implement the factory and the new `init_db() -> AsyncPostgresSaver`.** Remove `graph = builder.compile()`.
- [ ] **Step 4: Update entry points and tests.** `main.run` and the API lifespan do `app_graph = build_graph(await init_db())` and pass the graph down (`drive`, `new`, `history`, `open_workflow` take it as an argument). In the API it lives on `app.state.graph`; endpoints read it through a `get_graph(request)` dependency. `tests/test_main.py` stubs `init_db` to return an `InMemorySaver`.
- [ ] **Step 5: Run the full suite and pyright.** Expected: previous count + 1, 0 errors.
- [ ] **Step 6: Commit** `refactor: build_graph factory replaces the mutated module graph`.

---

### Task 3: Migration 0006 — lifecycle columns and timestamptz

**Concept (explain first):** stored status is a *projection* of the graph's state (roadmap D3), refreshed in the same UPDATE that releases the lease. And why `timestamp` (naive) is a bug waiting for a second timezone, and how `USING col AT TIME ZONE ...` converts values that `now()` wrote in the server's zone.

**Files:**
- Create: `migrations/versions/0006_workflow_lifecycle.py`
- Modify: `autoflow/models.py`, `CLAUDE.md`
- Test: `tests/test_migrations.py`

**Interfaces:**
- Produces on `models.Workflow`: `status` text not null (server default `queued`), `resume_value` text null, `idempotency_key` text null, `error_code` text null, `lease_owner` text null, `lease_expires_at` timestamptz null, `run_attempt` int not null default 0, `updated_at` timestamptz default now. Unique constraint on `(owner_actor_id, idempotency_key)`. Index on `(status, lease_expires_at)`. `models.Timestamp = DateTime(timezone=True)` used for every timestamp column in every model (`workflows.created_at`, `actors.created_at`, `tool_executions.started_at/finished_at`, `audit_events.ts`, `approvals.requested_at/expires_at/decided_at`).

- [ ] **Step 1: Failing tests in `tests/test_migrations.py`:** `test_workflow_lifecycle_columns_exist` (all names above present in `information_schema.columns`); `test_timestamps_are_timezone_aware` (every column named in the interface has `data_type = 'timestamp with time zone'`); `test_existing_workflows_are_backfilled_stopped` (downgrade to `0005`, insert a `workflows` row, upgrade to head, its `status == 'stopped'`; a row inserted after the upgrade defaults to `queued`); `test_upgrade_from_an_empty_schema` (downgrade to `base`, upgrade to head, tables `workflows`, `tool_executions`, `audit_events`, `actors`, `approvals` exist; always finishes at head in a `finally`). The existing `test_models_and_migrations_agree` must stay green.
- [ ] **Step 2: Run them; expect** failures on missing columns.
- [ ] **Step 3: Edit the models, then generate the revision** with `uv run alembic revision --autogenerate -m "workflow lifecycle"` and review it: rename to `0006_workflow_lifecycle`; add the `UPDATE workflows SET status = 'stopped'` backfill after the column is added (the server default applies only to new rows); the timestamp conversions use `postgresql_using="col AT TIME ZONE current_setting('TimeZone')"`; `downgrade` reverses every change.
- [ ] **Step 4: Fix any code that compared or built naive datetimes** (`grep -n "datetime" autoflow`); `approvals.py` uses `func.now()` in SQL, so it should need nothing.
- [ ] **Step 5: Run `tests/test_migrations.py`, then the full suite and pyright.** Expected: all green.
- [ ] **Step 6: Commit** `feat: workflow lifecycle columns and timestamptz`.

---

### Task 4: `workflows.py` — the store and compare-and-set transitions

**Concept (explain first):** compare-and-set as the only way a status changes: `UPDATE ... WHERE status = ANY(:allowed)` returns whether *you* won. Two concurrent callers can't both succeed, and no lock is held between "read" and "write".

**Files:**
- Create: `autoflow/workflows.py`, `tests/test_workflows.py`
- Modify: `autoflow/db.py` (remove `add_workflow`, `get_workflow`, `list_workflows`), `autoflow/api.py`, `main.py`, `tests/test_db.py`, `tests/test_api.py`, `tests/test_main.py` (callers move to the new module), `CLAUDE.md`

**Interfaces:**
- Produces constants `QUEUED, RUNNING, AWAITING ("awaiting approval"), RECONCILE ("needs reconciliation"), STOPPED, FAILED, REJECTED, COMPLETED, CANCELLED`, and `TERMINAL = (FAILED, REJECTED, COMPLETED, CANCELLED)`.
- `async create(workflow_id: str, request: str, owner_actor_id: int | None = None, idempotency_key: str | None = None) -> tuple[Workflow, bool]`: `INSERT ... ON CONFLICT DO NOTHING` on `(owner_actor_id, idempotency_key)`, status `queued`; returns the row and whether it was created. A repeated key returns the existing row with `created=False`. A NULL owner or NULL key never conflicts.
- `async get(workflow_id: str) -> Workflow | None`
- `async list_workflows(limit: int = 20, offset: int = 0, owner_actor_id: int | None = None, status: str | None = None) -> list[Workflow]` (newest first; filters only when given)
- `async enqueue(workflow_id: str, allowed_from: tuple[str, ...], resume_value: str | None = None) -> bool`: CAS to `queued`, stores `resume_value` (NULs stripped with `ledger.strip_nul`), bumps `updated_at`.
- `async cancel(workflow_id: str) -> bool`: CAS from `QUEUED, AWAITING, RECONCILE, STOPPED` to `CANCELLED`.

- [ ] **Step 1: Failing tests in `tests/test_workflows.py`** (real Postgres; each starts by truncating `workflows CASCADE`): `test_create_returns_queued_row`; `test_same_key_same_owner_returns_the_existing_row` (`created` False, same id); `test_same_key_different_owner_is_independent`; `test_no_key_never_conflicts` (two rows, both created); `test_enqueue_only_from_allowed_status` (a `completed` row returns False and is unchanged); `test_enqueue_stores_resume_value_without_nul`; `test_concurrent_enqueue_has_one_winner` (`asyncio.gather` of ten `enqueue` calls on one `awaiting approval` row: exactly one True); `test_cancel_allowed_statuses_and_refused_when_running_or_terminal`; `test_list_filters_by_status_owner_and_offset`.
- [ ] **Step 2: Run them; expect** `ModuleNotFoundError: autoflow.workflows`.
- [ ] **Step 3: Implement the module** with `db.session()`. Move the three old functions in (`add_workflow` is replaced by `create`); update `main.py`, `api.py` and the tests that called them (the CLI creates rows with `create(...)`).
- [ ] **Step 4: Review Focus test `test_cancel_and_claim_race_has_one_winner`** is written in Task 5 where `claim` exists; leave a pointer here only in the commit message.
- [ ] **Step 5: Run the full suite and pyright. Commit** `feat: workflows store with compare-and-set transitions`.

---

### Task 5: Leases — claim, heartbeat, finish

**Concept (explain first):** a lease is "I own this workflow until time T, and I will keep extending T while I'm alive". If the owner dies, T passes and anyone may take over; each takeover bumps `run_attempt`, the **fencing token**, so the old owner's later writes can be recognised and refused. `SKIP LOCKED` lets many workers ask at once without queueing on one row.

**Files:**
- Modify: `autoflow/workflows.py`, `CLAUDE.md`
- Test: `tests/test_leases.py`

**Interfaces:**
- Produces `@dataclass(frozen=True) Fence(workflow_id: str, owner: str, attempt: int)`; `@dataclass(frozen=True) Claim(workflow: Workflow, fence: Fence, resume_value: str | None)`; `class LeaseLost(Exception)`.
- `async claim_next(owner: str, ttl_s: float) -> Claim | None`: one UPDATE choosing the oldest row that is `queued` or (`running` and `lease_expires_at < now()`), `FOR UPDATE SKIP LOCKED`; sets `status='running'`, `lease_owner`, `lease_expires_at = now() + ttl`, `run_attempt = run_attempt + 1`; returns the `resume_value` the row held *before* it is cleared.
- `async claim(workflow_id: str, owner: str, ttl_s: float, allowed_from: tuple[str, ...], resume_value: str | None = None) -> Claim | None`: same, for one named workflow; allowed when `status` is in `allowed_from` or the lease is expired; an explicit `resume_value` argument wins over the stored one.
- `async heartbeat(fence: Fence, ttl_s: float) -> bool`: extends the lease only if `lease_owner` and `run_attempt` still match.
- `async finish(fence: Fence, status: str, error_code: str | None = None) -> bool`: one fenced UPDATE: sets `status`, `error_code`, clears `lease_owner`, `lease_expires_at`, `resume_value`; False when the fence no longer matches.
- `async check_fence(session: AsyncSession, fence: Fence | None) -> None`: returns at once for `None`; otherwise `SELECT ... FOR SHARE` the row and raises `LeaseLost` unless `lease_owner` and `run_attempt` match (expiry is not checked: only a takeover, which bumps the attempt, invalidates a fence).

- [ ] **Step 1: Failing tests in `tests/test_leases.py`:** `test_claim_next_takes_the_oldest_queued_and_sets_lease`; `test_claim_next_returns_none_when_nothing_is_runnable`; `test_two_claimers_one_workflow_one_winner` (gather two `claim_next`, exactly one non-None); `test_ten_claimers_five_workflows_each_taken_once`; `test_expired_lease_is_reclaimed_with_a_higher_attempt` (ttl 0.1s, sleep, second owner claims; `fence.attempt` is 2); `test_live_lease_is_not_reclaimed`; `test_heartbeat_extends_the_lease_for_the_owner_only`; `test_finish_with_a_stale_fence_changes_nothing` (returns False, row keeps the new owner's lease); `test_finish_clears_lease_and_stores_status_and_error_code`; `test_claim_returns_the_stored_resume_value_once` (second claim after finish and re-enqueue without a value gets `None`); `test_claim_specific_from_awaiting_with_explicit_resume_value`; `test_cancel_and_claim_race_has_one_winner` (gather `cancel` and `claim_next` on one `queued` row: exactly one succeeds, and the final status is `cancelled` or `running`, never both); `test_check_fence_raises_for_a_stale_attempt_and_passes_for_none`.
- [ ] **Step 2: Run them; expect** `AttributeError: claim_next`.
- [ ] **Step 3: Implement the functions.** `claim_next` is one `UPDATE ... WHERE id = (SELECT id ... ORDER BY updated_at LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING`; the old `resume_value` comes from a CTE or subselect because `RETURNING` shows new values.
- [ ] **Step 4: Run `tests/test_leases.py` three times** (races must not be flaky), then the full suite and pyright.
- [ ] **Step 5: Commit** `feat: workflow leases with fencing token`.

---

### Task 6: Fence the writes; make `restart` a compare-and-set

**Concept (explain first):** a fence is only useful if the writes check it *inside the same transaction as the write*. Checking, then writing, in two steps leaves a window where a takeover happens in between. `FOR SHARE` on the workflow row makes a takeover wait until our write commits.

**Files:**
- Modify: `autoflow/ledger.py`, `autoflow/approvals.py`, `autoflow/nodes.py`, `autoflow/graph.py`, `CLAUDE.md`
- Test: `tests/test_fencing.py`; adjust `tests/test_ledger.py` for the `restart` signature

**Interfaces:**
- Consumes: `workflows.Fence`, `workflows.check_fence`, `workflows.LeaseLost`.
- Produces: `fence: Fence | None = None` as a trailing keyword on `ledger.begin`, `finish`, `restart`, `resolve` and `approvals.request`; each calls `check_fence` first in its own transaction and raises `LeaseLost`. `ledger.restart(key: str, expected: str, fence: Fence | None = None) -> ToolExecution | None`: `UPDATE ... WHERE idempotency_key = :key AND status = :expected`; `None` when the row is no longer in the status the caller saw. `config_for(workflow_id: str, fence: Fence | None = None) -> RunnableConfig` puts the fence in `configurable["fence"]`. `approve_plan_node`, `approve_tools_node`, `reconcile_node` and `tools_node` take `(state, config)` and pass `config["configurable"].get("fence")` to the calls above.

- [ ] **Step 1: Failing tests in `tests/test_fencing.py`:** for each of `ledger.begin`, `ledger.finish`, `ledger.resolve`, `approvals.request`: `test_<fn>_with_a_stale_fence_raises_and_writes_nothing` (claim as owner A, let the lease expire, claim as owner B, call with A's fence, expect `LeaseLost` and an unchanged table); `test_current_fence_writes_normally`; `test_no_fence_behaves_as_before`; `test_restart_changes_only_the_expected_status` (a row in another status returns `None` and is unchanged); `test_tools_node_with_a_stale_fence_stops_before_running_the_tool` (use the `ledger_tools` fixture: tool never invoked, `LeaseLost` propagates).
- [ ] **Step 2: Run them; expect** `TypeError: unexpected keyword 'fence'`.
- [ ] **Step 3: Implement.** In `tools_node` the `restart` call passes the status of the row it just read; a `None` result raises `RuntimeError("ledger row changed concurrently")` (the run stops and stays resumable).
- [ ] **Step 4: Update `tests/test_ledger.py`** for `restart(key, expected)`; list each changed test in the commit message.
- [ ] **Step 5: Run the full suite and pyright. Commit** `feat: fence ledger and approval writes; restart is a compare-and-set`.

---

### Task 7: `service.run_claimed` — run, heartbeat, project, never leak

**Concept (explain first):** the run loop around a claim: start a heartbeat task, run the graph, and always end by writing the derived status through `finish(fence, ...)`. If a heartbeat fails the lease is gone, so the run is cancelled and nothing is written. Errors are reduced to a class name before they reach a database row or a client.

**Files:**
- Create: `autoflow/service.py`, `tests/test_service.py`
- Modify: `autoflow/config.py`, `.env.example`, `CLAUDE.md`

**Interfaces:**
- Consumes: `workflows.Claim/Fence/claim/finish/heartbeat`, `graph.run_graph/config_for/workflow_status`, `audit.safe_label`.
- Produces: `class ServiceError(Exception)` with `kind: Literal["not_found", "conflict", "invalid"]`, `code: str`, `message: str` (used from Task 10); `async run_claimed(graph, claim: Claim) -> str | None`: returns the status it stored, or `None` when the lease was lost; `async run_now(graph, workflow_id: str, owner: str, *, allowed_from: tuple[str, ...], resume_value: str | None = None) -> str | None`: `workflows.claim`, then `run_claimed`; `None` when the claim was refused. `config.LEASE_TTL_SECONDS`, read at call time through the module (`config.LEASE_TTL_SECONDS`, so tests can patch it).
- Payload rule inside `run_claimed`: no checkpoint for the thread yet → `WorkflowState(request=workflow.request)`; else `Command(resume=claim.resume_value)` when it is not `None`; else `None` (continue from the checkpoint).
- Error rule: an `Exception` from the graph is caught, the status is still derived from the snapshot (`stopped` or `failed`), and `error_code = audit.safe_label(type(e).__name__)` is stored with an `audit` event `run_failed` (workflow id, class name, never the message). `BaseException` (cancel, process death) propagates and leaves the lease to expire.

- [ ] **Step 1: Failing tests in `tests/test_service.py`** (use the `fake` LLM, `app_graph`, `fake_tools`): `test_new_workflow_runs_to_the_approval_pause_and_stores_status` (row ends `awaiting approval`, lease cleared); `test_resume_value_is_passed_to_the_graph` (a `needs reconciliation` row queued with an answer); `test_failed_run_stores_stopped_and_the_class_name_only` (`FakeLLM.failures = [RuntimeError("secret-token-123")]` exhausts retries as `RuntimeError`; the row has `error_code == "RuntimeError"`; no audit row or workflow column contains `secret-token-123`); `test_lost_lease_cancels_the_run_and_writes_nothing` (patch `LEASE_TTL_SECONDS` to 0.3, make a node block 2s, a second owner claims after expiry; the first run returns `None`, its `finish` did not change the row, the tool/LLM call count shows the cancelled run stopped); `test_heartbeat_keeps_a_long_run_alive` (a node blocks 1s with ttl 0.3, no other claimer can take it; run completes normally); `test_run_now_returns_none_when_the_claim_is_refused`.
- [ ] **Step 2: Run them; expect** `ModuleNotFoundError: autoflow.service`.
- [ ] **Step 3: Implement `run_claimed`:** `asyncio.create_task` for the graph run and for the heartbeat loop (interval `LEASE_TTL_SECONDS / 3`); when `heartbeat` returns False, cancel the run task and return `None`; the heartbeat task is always cancelled in `finally`. Pass `config_for(id, fence)` to `run_graph`.
- [ ] **Step 4: Run the full suite and pyright. Commit** `feat: service.run_claimed with heartbeat and status projection`.

---

### Task 8: Worker

**Concept (explain first):** a worker is a loop: claim, run, repeat; sleep when nothing is runnable. The same `claim_next` that starts new work also *is* the recovery sweep, because an expired `running` lease is runnable.

**Files:**
- Create: `autoflow/worker.py`, `tests/test_worker.py`
- Modify: `autoflow/config.py`, `.env.example`, `CLAUDE.md`

**Interfaces:**
- Produces: `async run_once(graph, owner: str) -> bool` (one `claim_next` + `run_claimed`; True when it ran something); `async run_forever(graph, owner_prefix: str, stop: asyncio.Event) -> None` (`WORKER_CONCURRENCY` loops named `f"{owner_prefix}-{n}"`, each sleeping `WORKER_POLL_SECONDS` when idle, exiting when `stop` is set; an exception in one iteration is caught and the loop continues); `python -m autoflow.worker` entry: `init_db`, `connect_tools`, `build_graph`, run until SIGINT/SIGTERM, then `close_tools`, `close_db`. `config.WORKER_POLL_SECONDS`, `WORKER_CONCURRENCY`, `RUN_EMBEDDED_WORKER`.

- [ ] **Step 1: Failing tests in `tests/test_worker.py`:** `test_run_once_runs_a_queued_workflow_and_reports_true`; `test_run_once_with_nothing_queued_is_false`; `test_two_workers_race_one_runs` (two `run_once` gathered on one queued workflow with a counting `FakeLLM`: exactly one planner call, exactly one `True`); `test_a_dead_workers_workflow_is_taken_over` (claim as A with ttl 0.2s and never run it, sleep past expiry, `run_once` as B runs it; `fence.attempt == 2`); `test_run_forever_stops_when_the_event_is_set`; `test_run_forever_survives_an_error_in_one_run` (first run raises, the next queued workflow still runs).
- [ ] **Step 2: Run them; expect** `ModuleNotFoundError: autoflow.worker`.
- [ ] **Step 3: Implement.** Add a `worker` fixture in `tests/conftest.py`: starts `run_forever` as a task with `WORKER_POLL_SECONDS=0.05`, yields, sets `stop`, awaits the task (used by API tests in Tasks 9 and 10).
- [ ] **Step 4: Run the full suite and pyright. Commit** `feat: worker loop with lease-based recovery`.

---

### Task 9: API foundations — package, error model, `202`, Idempotency-Key, list and wait

**Concept (explain first):** the `202 Accepted` contract (D1): the request records intent and returns; the worker does the work; the client polls (`GET`, optionally `?wait=`). Also why an error body needs a `request_id` (support can find the one request) and why the `500` body is generic (the exception text is for logs, not clients).

**Files:**
- Create: `autoflow/api/__init__.py`, `autoflow/api/deps.py`, `autoflow/api/schemas.py`, `autoflow/api/routes.py`; delete `autoflow/api.py`
- Modify: `tests/test_api.py`, `.env.example`, `CLAUDE.md`
- Test: `tests/test_api.py`

**Interfaces:**
- `autoflow.api:app` still works for `uvicorn autoflow.api:app`. `deps.py`: `current_actor`, `require_role`, `ensure_visible` (now reads `workflows.get`; a missing row is 404 for everyone), `get_graph`. `schemas.py`: `WorkflowOut` (same fields; `status` is the stored value; `plan`, `results`, `pending`, `interrupt_id` come from the checkpoint when one exists; `error` is the state's `error`, else `"Run stopped (<error_code>); resume to retry"` when the row has an `error_code`, else null), `WorkflowSummary`. Error handlers in `__init__.py` return `{"code", "message", "request_id"}` for `HTTPException` (codes `unauthorized`, `forbidden`, `not_found`, `conflict`, `invalid_request`), for `RequestValidationError` (`invalid_request`, field names only, never the submitted values) and for any other exception (`500`, `internal_error`, message `"Something went wrong"`). A middleware gives each request an id (uuid4 hex), returns it in the `X-Request-ID` header, and the body id equals the header.
- Endpoints in this task: `POST /workflows` → **202**, optional `Idempotency-Key` header (1 to 128 characters after stripping, else 422): `workflows.create(...)`; a repeated key by the same owner returns **200** with the existing workflow, unless the stored `request` differs, which is **409** `conflict`. `GET /workflows/{id}?wait=<0..30 seconds, default 0>`: while the stored status is `queued` or `running`, polls the row every 0.2s until it changes or `wait` passes, then returns whatever it is (never an error for a timeout). `GET /workflows?status=&limit=(1..100, default 20)&offset=`: reads only the table (no checkpoint reads), filtered by owner for `requester`.
- Lifespan: `init_db`, `build_graph` on `app.state.graph`; when `RUN_EMBEDDED_WORKER` is `1`: `connect_tools` and a `run_forever` task, stopped and awaited at shutdown.

- [ ] **Step 1: Failing tests in `tests/test_api.py`** (use `client`, `worker`): `test_create_returns_202_queued_then_poll_until_awaiting_approval` (helper `settle(client, id)` = `GET ?wait=10` until status leaves `queued`/`running`); `test_idempotency_key_twice_returns_the_same_workflow_and_one_plan_call` (200 on the replay, `FakeLLM` planner called once); `test_idempotency_key_with_a_different_request_is_409`; `test_idempotency_key_from_another_actor_is_independent`; `test_blank_or_overlong_idempotency_key_is_422`; `test_wait_returns_current_status_when_nothing_changes` (no worker: returns `queued` after `wait=1` in about 1s, 200); `test_list_filters_by_status_and_paginates`; `test_list_does_not_read_checkpoints` (patch `app.state.graph.aget_state` to raise; list still 200); `test_error_body_shape_for_401_403_404_409_422` (each has `code`, `message`, `request_id`, and the body id equals `X-Request-ID`); `test_unhandled_exception_is_a_generic_500` (patch a route dependency to raise `RuntimeError("secret-token-123")`; the body does not contain it); `test_422_does_not_echo_the_submitted_value`; `test_workflow_without_a_row_is_404`.
- [ ] **Step 2: Run them; expect** failures (old contract).
- [ ] **Step 3: Implement the package.** Move code in file-sized pieces; keep behaviour of auth, roles and visibility exactly (`SEES_ALL`, 404 for hidden). The decision endpoints keep their current bodies for now; they are rewritten in Task 10 (until then they may be marked `xfail` in the old tests, listed in the commit message).
- [ ] **Step 4: Update the old tests of `POST /workflows`, `GET`, list and auth** to the new contract (`settle` after creation; error bodies); list each changed test in the commit message.
- [ ] **Step 5: Run the full suite and pyright. Commit** `feat: API package, error model, 202 with Idempotency-Key, list and wait`.

---

### Task 10: Decisions, reconcile, resume and cancel through the service

**Concept (explain first):** with a durable queue the decision endpoints do two small atomic things and return: record the human's decision (hash-bound compare-and-set, unchanged from phase 3), then `enqueue` the workflow with the resume value. The graph run happens in a worker.

**Files:**
- Modify: `autoflow/service.py`, `autoflow/api/routes.py`, `tests/test_api.py`, `tests/test_service.py`, `tests/test_phase3_acceptance.py` (API-level lines adapt to `settle`), `CLAUDE.md`

**Interfaces:**
- Produces in `service.py` (raise `ServiceError(kind, code, message)`; the routes map `not_found`→404, `conflict`→409, `invalid`→422 and put `code` in the error body):
  - `async decide_approval(graph, workflow_id: str, approval_id: str, decision: str, payload_hash: str, feedback: str, actor_name: str) -> None`: `invalid` for `revise` on a `tool_batch` row; checks the stored status is `awaiting approval` and that the pending interrupt's `approval_id` matches (`stale_approval_id`); `approvals.decide(...)` (its `ApprovalConflict` reasons become `conflict` with codes `approval_stale`, `approval_not_pending`, `approval_expired`, same messages as phase 3); records the same `approval_refused` / `approval_decided` audit events as phase 3; then `workflows.enqueue(id, (AWAITING,), "decided")`, `conflict` if it returns False.
  - `async answer_reconcile(graph, workflow_id: str, answer: str, interrupt_id: str, actor_name: str) -> None`: status must be `needs reconciliation` and `interrupt_id` must match the pending one; audits `reconcile_decided` (decision word only); `workflows.enqueue(id, (RECONCILE,), answer)`.
  - `async resume(graph, workflow_id: str) -> None`: from `stopped` (`resume_value` None), or from `awaiting approval` when the pending approval row is no longer `pending` (`resume_value` `"decided"`); otherwise `conflict`.
  - `async cancel(workflow_id: str, actor_name: str) -> None`: `workflows.cancel`, audit `workflow_cancelled`; `conflict` when it returns False.
- Endpoints: the three existing decision routes keep paths and roles; each returns **202** with the current `WorkflowOut`. New `POST /workflows/{id}/cancel` (any actor who can see the workflow), 202.

- [ ] **Step 1: Failing tests in `tests/test_service.py` and `tests/test_api.py`:** `test_approve_enqueues_and_a_worker_finishes_the_step`; `test_two_approvers_at_once_one_wins_one_409` (gather two decisions, one 202 and one 409, one `approval_decided` audit row); `test_decision_on_a_running_workflow_is_409_and_audited`; `test_stale_approval_id_is_409`; `test_revise_a_tool_approval_is_422`; `test_reconcile_enqueues_with_the_answer_and_audits_only_the_word`; `test_reconcile_with_a_stale_interrupt_id_is_409`; `test_resume_stopped_workflow_and_resume_after_a_lost_decision`; `test_resume_when_running_is_409`; `test_cancel_queued_and_awaiting_workflows`; `test_cancel_running_is_409`; `test_cancelled_workflow_is_never_claimed` (worker running; status stays `cancelled`); `test_requester_cannot_cancel_someone_elses_workflow_404`; `test_expired_approval_is_resumed_as_a_denial`.
- [ ] **Step 2: Run them; expect** failures.
- [ ] **Step 3: Implement the service functions and rewrite the routes** (delete `claim`, `running`, `running_lock`). Remove the `xfail` marks from Task 9; adapt `test_phase3_acceptance.py` API-level tests to `settle`; list every changed test in the commit message.
- [ ] **Step 4: Run the full suite and pyright. Commit** `feat: decision, reconcile, resume and cancel enqueue through the service`.

---

### Task 11: CLI on the service

**Concept (explain first):** the CLI is just another process that wants to run a workflow, so it claims a lease like a worker does. That removes the phase 2 "stopped can't be told apart from running elsewhere" problem: a live lease says someone is running it.

**Files:**
- Modify: `main.py`, `tests/test_main.py`, `CLAUDE.md`

**Interfaces:**
- Consumes: `service.run_now`, `workflows.create/get/list_workflows`, `approvals.decide`.
- Behaviour: `new` creates the row with `workflows.create` and runs it with `run_now(graph, id, owner, allowed_from=(QUEUED,))`. `open` reads the stored row: `running` with a live lease prints `Workflow is running (owner <lease_owner>); try again later.` and exits; `stopped` still asks "Resume?" (a human choice, no longer a warning about other processes); an `awaiting approval` or `needs reconciliation` workflow asks the human, decides with `approvals.decide(..., "cli")` (unchanged), then continues with `run_now(..., resume_value=...)`. `history` reads statuses from the table (no checkpoint reads). `owner` is `f"cli-{pid}"`.

- [ ] **Step 1: Failing tests in `tests/test_main.py`:** `test_open_a_running_workflow_does_not_start_a_second_run` (lease held by another owner; `graph.ainvoke` never called); `test_open_a_crashed_workflow_with_an_expired_lease_resumes_it`; `test_history_lists_stored_status_without_reading_checkpoints`; `test_new_workflow_row_ends_with_the_projected_status`.
- [ ] **Step 2: Run them; expect** failures.
- [ ] **Step 3: Implement.** Keep `ask`, `show_pending`, `decide_pending` and Ctrl-C handling as they are; replace the `run_graph` calls with `run_now`.
- [ ] **Step 4: Update the affected existing tests** (23 in the file; most should pass unchanged); list the changed ones in the commit message.
- [ ] **Step 5: Run the full suite and pyright. Commit** `feat: CLI runs workflows through the service and leases`.

---

### Task 12: Acceptance tests and documentation

**Files:**
- Create: `tests/test_phase4_acceptance.py`
- Modify: `CLAUDE.md` (layout, Graph/API/Persistence sections, "Known limits carried into phase 4 and later", phase list, commands, new config, dependency list unchanged), `docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md` (mark Phase 4 done, list the deviations above), `README.md` only if it names the old API contract

One test per roadmap acceptance line, each named after it:

- [ ] **Step 1: Write the tests (they should pass; any failure is a bug in an earlier task):**
  - `test_alembic_upgrade_from_empty_and_downgrade_one_step_and_no_drift`: upgrade on an empty schema, downgrade one step, upgrade again, `compare_metadata(...) == []`.
  - `test_two_workers_race_for_one_workflow_one_runs`: two `run_once` on one queued workflow; one planner call; the loser gets `False`.
  - `test_killed_worker_is_taken_over_without_a_duplicate_tool_call`: worker A runs a workflow whose step calls a write tool (use `ledger_tools.save_once` or `save` with an approved batch) and is killed by a `BaseException` after the tool ran but before `ledger.finish` (`finish_fails_once` pattern); A's lease expires; worker B's `run_once` finishes the workflow; the write tool's invocation count is 1 and the ledger row ends `succeeded` or goes to `needs reconciliation` for a non-idempotent write, never run twice.
  - `test_zombie_worker_with_a_stale_fence_cannot_write_ledger_approval_or_status_rows`: after a takeover, the old fence fails `ledger.begin`, `approvals.request`, and `workflows.finish`; rows unchanged.
  - `test_same_idempotency_key_twice_is_one_workflow_and_one_plan_call` (through the API with a worker).
  - `test_api_contract_202_poll_and_error_model`: create → 202, poll to `awaiting approval`, approve → 202, poll to `completed`; one error response has the three fields.
  - `test_stored_status_matches_the_graph_projection`: for workflows in each reachable state (`awaiting approval`, `needs reconciliation`, `stopped`, `failed`, `rejected`, `completed`, `cancelled`) `workflows.get(id).status == workflow_status(snapshot)` (or `cancelled`, which has no graph equivalent). This is the roadmap's "reconcile check compares the two".
- [ ] **Step 2: Run the whole suite three times** (races and timing must not be flaky), then `uv run pyright`. Record the test count and pyright result in CLAUDE.md under "Status".
- [ ] **Step 3: Manual check by hand** (record the result in the final report, don't assume): start `uv run python -m autoflow.worker` in one terminal and `RUN_EMBEDDED_WORKER=0 uv run uvicorn autoflow.api:app` in another; create a workflow with `curl` and an `Idempotency-Key`; poll it; kill the worker with `kill -9` mid-run; start another worker and see it finish after the lease expires.
- [ ] **Step 4: Update CLAUDE.md:** replace "Status is never stored" and the `running` set / `claim` / single-worker text with the lease design; document the new config, the connection strategy, `python -m autoflow.worker`, the API contract (202, `Idempotency-Key`, `?wait=`, error body, cancel), the deviations as known limits (no FK, no fence on LangGraph's own checkpoint writes, graceful shutdown waits for lease expiry, offset pagination, existing rows `stopped`), and mark phase 4 done.
- [ ] **Step 5: Commit** `docs: phase 4 acceptance tests and docs`.

---

## Self-review

- **Spec coverage (roadmap Phase 4 steps):** split `models.py` (1) · remove `create_all` (already done in phase 2) · remaining migrations (3) · session helper (1) · connection strategy documented (1) · `service.py` (7, 10) · leases + `worker.py` + recovery sweep (5, 8) · `Idempotency-Key` (4, 9) · router split, error model, pagination and status filter from stored status (9) · `build_graph(checkpointer)` (2). Acceptance lines: migration up/down/no drift (3, 12), two workers race (5, 8, 12), kill a worker (8, 12), zombie fence (6, 12), idempotency key (9, 12), API contract and listed test changes (9, 10, 12). Carry-overs: CAS `restart` (6), timestamptz (3), `head_revision` to a thread (1), `graph` shadow (2); FK deliberately deferred (deviation 2).
- **Type consistency:** `Fence(workflow_id, owner, attempt)`, `Claim(workflow, fence, resume_value)`, `LeaseLost`, `enqueue(..., allowed_from: tuple[str, ...], resume_value)`, `claim(...)` and `run_now(..., allowed_from=...)` use the same parameter names in Tasks 4 to 11. `config_for(workflow_id, fence=None)` is defined in Task 6 and used in Task 7. `graph` is the compiled graph in `service`/`worker` signatures; `app.state.graph` is the FastAPI-side holder.
- **Proportion:** the plan describes interfaces and test names; bodies are left to the implementer except the one non-obvious SQL point (old `resume_value` from `RETURNING`).
