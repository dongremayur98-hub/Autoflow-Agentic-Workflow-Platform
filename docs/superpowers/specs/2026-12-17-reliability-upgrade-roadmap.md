# Autoflow upgrade: Phase 1 audit and phased plan

Plan mode only. Nothing has been changed, installed or run that writes (I did not run the test suite, because it writes to `autoflow_test`; the first action of Phase 2 is a baseline `uv run pytest` + `uv run pyright`).

## Context

Autoflow works end to end (phases 0-5 done): plan → human approves → multi-step tool-calling execution → approvals for writes → Postgres checkpoints → CLI + API → LLM retries and resume. The goal now is to turn it into a project you can defend in an AI-engineering interview. The honest summary of the audit: the *happy path and the LangGraph usage are good*; the weak spots are everything around **what happens when things go wrong or when someone hostile or concurrent is involved**: no record of external side effects, no timeouts, approvals that are not bound to anything and not authenticated, coordination that only exists inside one Python process, and zero logging.

What I inspected: all 8 modules in `autoflow/`, `main.py`, `mcp_servers/notes_server.py`, `mcp_servers.json`, `pyproject.toml` / `uv.lock` versions, `.env.example`, the 7 test files (92 tests, all passing; pyright clean) and `conftest.py`, `CLAUDE.md`, the 5 phase plans + phase-4 spec, git state (`main`, clean, **5 commits ahead of origin/main, unpushed**; stale local branch `phase-5-retries-recovery`), local Postgres (`autoflow`, `autoflow_test` exist). Versions: langgraph 1.3.4, langchain 1.7.0, langchain-mcp-adapters 0.3.2, mcp 1.30.0, sqlalchemy 2.1.10, fastapi 0.168.1, langgraph-checkpoint-postgres 3.3.0. No Alembic, no Dockerfile, no CI, no linter, README is 2 lines.

Library facts I checked against current docs (Context7): LangGraph has a per-call `durability` option (`"exit" | "async" | "sync"`; `async` has "a small risk" of losing a checkpoint on crash, `sync` writes before the next step starts). `langchain-mcp-adapters` supports `tool_interceptors` (onion-style wrappers around every tool call: we can validate, time out and ledger there) and `tool_name_prefix=True` (avoids name collisions). Both are used in the plan.

> **Corrections after the Phase 2 code check (2026-12-17):**
> - Baseline is 92 tests passing and pyright clean, not "about 95".
> - LangGraph's default durability is `"async"` and can only be set per call (`ainvoke(..., durability="sync")`), not at compile time.
> - The MCP interceptor can rewrite `args` but not `_meta`, so Phase 2 injects the idempotency key in `tools_node`, not in an interceptor.
> - **Phase 2 keeps the lifecycle in graph state** (`outcome`, `error`) and does not add the stored `workflows.status` column; that column moves to Phase 4 together with leases, where it pays off. Decision D3 still stands.
> - Phase 2 has no `errors.py`; failure classification lives in `autoflow/execution.py`.
> - Phase 2 acceptance "ten concurrent resumes": the ledger guarantees one *creation* per call and writes never run twice; read-only calls can still repeat until Phase 4 leases stop concurrent runs.

---

## 1. Code audit: what exists vs what is missing

| Area (your list) | Exists today | Missing |
|---|---|---|
| Plan, approve, execute graph | `plan → approve_plan → execute ⇄ approve_tools → tools`, hand-wired, revise loop, round cap, `RemoveMessage` reset per step | Typed lifecycle, validation of plan (size, empty, steps), guard against degenerate step results |
| Persistence | Async SQLAlchemy `workflows` table (3 columns) + `AsyncPostgresSaver` | Stored status, ownership, migrations, approvals/executions/audit tables |
| Retries | `RetryPolicy` on `plan`/`execute`, `is_transient` by status code, resume from checkpoint, `prepare_resume` rewind for interrupted write batches | Tool-level retry/timeout, permanent-vs-transient *workflow* outcomes, any execution record (LLM node retries already jitter: `RetryPolicy.jitter` defaults to True) |
| Human approval | `interrupt()` for plan and for non-read-only tool batches, `interrupt_id` echo check (stale guard) | Binding to payload hash, persistence of the decision, who decided, authz, expiry |
| MCP | Config-driven stdio servers, env isolation per server, `readOnlyHint` gating, `approval: always` override | Allowlists, tool schemas pinned, input/output validation, timeouts, reconnect, name prefixing, SSRF/egress control, pinned `fetch` version |
| API | 5 endpoints, `WorkflowOut`, 404/409, per-process `running` set + lock | Auth, Idempotency-Key, durable claim, background execution, error model, pagination/filtering |
| Observability | nothing (`grep logging` returns zero hits in `autoflow/`) | Logs, traces, usage/cost, audit trail, redaction |
| Tests | Strong graph/resume/API coverage with a good `FakeLLM`; real-Postgres tests; real notes MCP server over stdio | Concurrency on real Postgres, DB-disconnect, MCP server death, timeout-after-success, authz, stale/replayed approvals, CI |
| Project quality | Clean flat code, honest CLAUDE.md threat model | README, diagrams, Docker, CI, lint/format, coverage, `[build-system]` (package isn't installable; `pythonpath` hack) |

## 2. Critical bugs and architectural weaknesses (ranked, with evidence)

Severity: **P0** = wrong or unsafe behaviour you would be asked about in an interview. **P1** = important robustness gap. **P2** = quality.

### P0

1. **No execution ledger, so writes are at-least-once with a known hole.** `tools_node` ([nodes.py:106-119](autoflow/nodes.py#L106-L119)) runs calls one by one and only returns the results at the end; if the process dies after `save_note` ran but before the batch checkpoints, nothing records that it ran. `prepare_resume` ([graph.py:57-62](autoflow/graph.py#L57-L62)) papers over it by *asking the human again*, which still lets a duplicate write happen if they say yes, and does nothing for tools that need no approval. CLAUDE.md admits this ("at-least-once"). Impact: duplicate notes, duplicate emails/payments with real tools.
2. **No timeouts anywhere.** No timeout on `tool.ainvoke` (nodes.py:115), on `llm` (`init_chat_model` at [config.py:10](autoflow/config.py#L10) has no `timeout`/`max_retries`), or on a request. A hung MCP server or LLM call hangs the workflow and the HTTP request forever. And when a timeout is added naively, a tool that *succeeded* but answered late gets recorded as "failed" and retried: the timeout-after-success problem. Needs an explicit `outcome_unknown` state.
3. **Approvals are not bound, persisted or attributed.** `approve_tools_node` ([nodes.py:91-103](autoflow/nodes.py#L91-L103)) returns on any `"yes"`/`"y"` string; nothing hashes the calls shown, nothing is written to Postgres except the checkpoint, nobody is recorded as the approver. The API has **no authentication at all** ([api.py](autoflow/api.py)): anyone who can reach it can approve a write. `interrupt_id` stops a stale click but is not an integrity check on the payload.
4. **Tool trust is based on server-declared annotations, and `fetch` runs unattended.** `is_read_only` ([tools.py:6-8](autoflow/tools.py#L6-L8)) trusts `readOnlyHint`. `mcp_servers.json:11` runs `uvx mcp-server-fetch` **unpinned**, downloaded on first use (supply chain). `fetch` can reach `localhost`, the Postgres port and cloud metadata addresses (SSRF), and is read-only so needs no approval. Combined with `search_notes` this is the exfiltration path documented in CLAUDE.md; today it is only documented, not prevented. All tools from all servers are loaded and bound to the LLM with no allowlist. Tool descriptions from third parties go into prompts unvetted. Tool outputs go back to the LLM unbounded and unmarked as untrusted.
5. **Coordination is process-local.** `running` set and `asyncio.Lock` ([api.py:58-59](autoflow/api.py#L58-L59)); two workers or an API + CLI can run the same workflow twice. A crashed process leaves a workflow that looks `stopped` and is indistinguishable from "running elsewhere" (CLAUDE.md "Known limit"). Nothing recovers it automatically.
6. **Status is inferred, and the inference is lossy.** `workflow_status` ([graph.py:45-54](autoflow/graph.py#L45-L54)) falls through to `"completed"` for anything with no pending task and not rejected. Consequences:
   - A permanent failure (LLM 401/400, bad plan) is reported `stopped` and invites an endless resume; there is no `failed`.
   - An empty plan approved → `completed` with no work. An LLM reply with empty text becomes a "completed" step result ([nodes.py:85](autoflow/nodes.py#L85)).
   - Malformed tool calls (`AIMessage.invalid_tool_calls`, plausible with small `gpt-oss-20b`) are ignored by `execute_node` ([nodes.py:82](autoflow/nodes.py#L82)), so the step "completes" with empty text. *(Plausible, I will confirm with a failing test first, not assume.)*
   - A denied write still ends `completed`; the only trace is prose in the result.

### P1

7. **Durability mode is never set.** LangGraph's default writes checkpoints asynchronously; the whole ledger/idempotency design assumes the checkpoint before a side effect is durable. Use `durability="sync"` on every `ainvoke` (verify the default in the first Phase 2 test).
8. **MCP session lifecycle.** One long-lived session per server in a module-global list ([mcp_client.py:16](autoflow/mcp_client.py#L16)); if a server dies, every later call fails until the process restarts: no reconnect. `tools.extend` with no prefix ([mcp_client.py:62](autoflow/mcp_client.py#L62)) → two servers exposing the same tool name collide; `find_tool` returns the first. `$VAR` (no braces) in server env is expanded by `expandvars` but only `${VAR}` is checked for missing ([mcp_client.py:35-38](autoflow/mcp_client.py#L35-L38)).
9. **Notes server shares the app's `DATABASE_URL`** ([notes_server.py:13](mcp_servers/notes_server.py#L13), `mcp_servers.json:6`): a tool process holding full credentials to the checkpoint and workflow tables. Needs a separate DB role/schema. `save_note` ([notes_server.py:59-66](mcp_servers/notes_server.py#L59-L66)) has no idempotency key.
10. **Zero observability.** No logs, no request IDs, no per-node timing, no token usage or cost, no audit trail of who approved what. `except Exception as e: error = str(e)` ([api.py:100-101](autoflow/api.py#L100-L101)) returns raw exception text (may contain provider/DB details) to clients.
11. **Schema by `create_all` at every startup** ([db.py:46-47](autoflow/db.py#L46-L47)), from every entry point: racy with multiple workers, no migration history. Two DB stacks (SQLAlchemy engine + psycopg pool) with separate connection budgets. `init_db` mutates the module-global compiled graph (`graph.checkpointer = ...`, [db.py:45](autoflow/db.py#L45)).
12. **API shape.** Requests block for the whole run (minutes: proxy timeouts, client-disconnect semantics unclear); `GET /workflows` does N+1 checkpoint reads ([api.py:114-124](autoflow/api.py#L114-L124)) and cannot filter by status; `POST /workflows` has no `Idempotency-Key`, so a retried client request creates two workflows; `request` has no max length (cost abuse); no limit on plan length, so an LLM can emit 50 steps.

### P2

13. CLI and API duplicate the run/resume/answer orchestration (`main.drive` vs `api.run/claim`): no shared service layer.
14. `config.py` reads required env vars and builds the LLM at import ([config.py:8-10](autoflow/config.py#L8-L10)); fine today, awkward for settings, per-node models and tests.
15. `decision: str` and a status string are untyped ([state.py:17](autoflow/state.py#L17)); should be `Enum`/`Literal`.
16. No README/diagrams/Docker/CI/lint; unpushed commits and a stale branch.

---

## 3. Target design (the "why" you'll explain in interviews)

### 3.1 Principle: deterministic code owns safety, the LLM only proposes
The LLM chooses steps and tool calls. **Plain code decides** whether a call is allowed, whether it needs approval, whether it already ran, and when to stop. Tool output is data, never an instruction to the policy layer.

### 3.2 Workflow lifecycle (stored, compare-and-set transitions)
```
created → planning → awaiting_plan_approval ─(reject)→ rejected
                 ↑            │(revise)→ planning
                 └────────────┘
          awaiting_plan_approval ─(approve)→ executing ⇄ awaiting_tool_approval
executing → completed
executing → failed                  (permanent error: auth, bad plan, policy violation, step failed)
executing → interrupted             (lease expired: crash/restart; recoverable)
executing → needs_reconciliation    (a write has outcome_unknown; a human decides)
any non-terminal → cancelled
```
Terminal: `completed`, `failed`, `rejected`, `cancelled`. Every transition is `UPDATE ... WHERE id=:id AND status = ANY(:allowed_from)`; zero rows updated = refused. The graph checkpoint stays the source of truth for *graph state*; the `workflows.status` column is a projection updated in the same transaction as the lease/approval change, and a `reconcile` check compares the two in tests. *(This reverses the CLAUDE.md rule "status is never stored"; see decision D3.)*

### 3.3 Execution ledger (`tool_executions`), the core of reliability
Idempotency key = `sha256(workflow_id, AIMessage.id, call_index)`. (Not the bare `tool_call_id`: nodes.py:109 shows providers can return empty ids.) Per call, in `tools_node`:
1. Policy check (allowlist, arg validation, approval requirement; section 3.4). Refusals are recorded and returned to the LLM as an error `ToolMessage`.
2. `INSERT ... ON CONFLICT DO NOTHING` a row `status=started` **in its own committed transaction before calling the tool**. If a row already exists, branch on its status:
   - `succeeded` → return the stored result, do not call the tool.
   - `failed_permanent` → return the stored error.
   - `started` / `outcome_unknown` → this is the crash/timeout hole: read-only tool → re-run; write tool → if the tool honours the idempotency key (our notes server will) re-run with the **same key**; otherwise → workflow `needs_reconciliation`, a human chooses retry / mark done / skip. Never silently re-run a non-idempotent write.
3. Call with `asyncio.timeout(policy.timeout)`; classify the result:
   - success → `succeeded` + stored (size-capped, redacted) result;
   - tool error with `isError` / 4xx-like → `failed_permanent`;
   - transport error, server died → `failed_transient`, bounded retries with exponential backoff **and jitter**, reconnect the session;
   - **timeout or cancellation after the request was sent → `outcome_unknown`** (the request may have succeeded). This is the timeout-after-success answer.
4. Each call is checkpointed/recorded individually, so a batch that dies halfway keeps the finished calls (fixes the "results only at the end" issue at nodes.py:119).

Honest limit to put in the README: exactly-once is impossible against a third-party tool that can't dedupe; the design gives *at-least-once delivery + idempotent consumer where we control the tool + human reconciliation where we don't*.

### 3.4 MCP security layer (`policy.py` + a `tool_interceptor`)
- `mcp_servers.json` gains per-server and per-tool policy: `allowed` tools (default deny: unlisted tools are **not loaded**, not merely gated), `class: read | write | destructive`, `timeout_s`, `max_output_bytes`, optional arg rules (e.g. `fetch.url` must be `https`, must not resolve to private/loopback/link-local ranges). Policy classification **overrides** `readOnlyHint`; annotations only ever make things stricter.
- Tool schema pinning: hash `name+description+inputSchema` at connect time, store in `tool_executions`/audit; a changed hash on reconnect disables the tool and raises an audit event (defends against changed descriptions).
- Input validation with `jsonschema` against the tool's own schema before every call (already a transitive dependency of `mcp`; I will declare it explicitly). Output validation: size cap, type check, wrapped in a clear "untrusted tool output" envelope in the `ToolMessage`.
- **Taint rule (deterministic, cheap, strong):** once any tool in the current step has returned untrusted external content (`fetch`), further tool calls in that step that can leave the system or write require approval even if classed read-only (`search_notes` → `fetch` exfil path closes). Pin `mcp-server-fetch` to an exact version. `tool_name_prefix=True` to prevent collisions. Give the notes server its own DB role.
- Tool outputs can only affect the LLM's text. Approval requirements, allowlists and status transitions are computed from code and DB only.

### 3.5 Approvals (`approvals` table + `actors`)
- The approval node writes an `approvals` row (`kind: plan | tool_batch`, canonical-JSON payload, `payload_hash`, `status: pending`, `expires_at`, `checkpoint_id`) **before** `interrupt()`; the interrupt payload carries `approval_id` and `payload_hash`.
- `POST .../approvals/{id}` takes `decision`, echoes `payload_hash`; server recomputes the hash from the pending payload, checks actor role, then does `UPDATE approvals SET status=..., decided_by=... WHERE id=:id AND status='pending'` (CAS). Replays and stale/expired approvals get 409; wrong hash 409; wrong role 403.
- Defence in depth: `tools_node` refuses to run a non-read call unless an `approved` row whose hash equals the hash of that exact call batch exists (the gate lives in deterministic code at execution time, not only at routing time).
- Auth: `actors` (id, name, role in `requester|approver|admin`, hashed API key). FastAPI `Depends(current_actor)`. Optional separation of duties: the requester cannot approve their own destructive tool call (config flag).
- Reject / revise / approve / resume all remain, with the free-text `yes/y/no/n` grammar replaced by explicit `decision` enum plus optional `feedback`; the CLI maps its prompts onto that.

### 3.6 Durable coordination (leases, multi-worker safe)
`workflows` gets `lease_owner`, `lease_expires_at`, `run_attempt` (fencing token). A worker claims with `UPDATE ... WHERE status IN (runnable) AND (lease_expires_at IS NULL OR lease_expires_at < now()) ... RETURNING` / `FOR UPDATE SKIP LOCKED`, heartbeats while running, and every ledger/approval write checks the fencing token so a zombie worker that lost its lease cannot write. An expired lease → `interrupted` → another worker picks it up → `prepare_resume` + ledger makes the re-run safe. Chosen over Postgres advisory locks because leases are *visible* (you can query "what was running when the process died"), which crash recovery needs; advisory locks can't enumerate lost work. Single shared `service.py` (plain functions: `start`, `decide`, `resume`, `cancel`) used by the API, worker and CLI, replacing the duplicated orchestration.

### 3.7 Observability and audit
- stdlib `logging` with a small JSON formatter, `contextvars` for `request_id/workflow_id/run_attempt/actor`, and a redaction filter (known secret env values, `Authorization`/`api_key`/`password` keys, `postgresql://user:pw@` URLs). No new dependency.
- One LangChain `AsyncCallbackHandler` passed via `config["callbacks"]` captures node start/end (`langgraph_node` metadata), LLM calls with `usage_metadata` (tokens, model, latency), tool start/end/error, and retries → `run_events` table. Cost = tokens × a configurable price table; `NULL` when the model has no price (we never invent a number).
- **Audit vs trace are separate**: `audit_events` is append-only (DB trigger blocks UPDATE/DELETE) and holds security facts (auth failures, approvals, ledger transitions, status transitions, policy refusals, reconciliation decisions); `run_events` is operational (timings, usage, retries).
- `GET /workflows/{id}/trace` and `/usage`; `/health` (liveness) and `/ready` (DB + MCP).

---

## 4. Proposed database changes (one Alembic migration per phase)

LangGraph's `checkpoints*` tables stay owned by `checkpointer.setup()` and are excluded from Alembic autogenerate.

| Table | Purpose | Key columns |
|---|---|---|
| `workflows` (alter) | workflow record + lifecycle + lease | `status`, `owner_actor_id`, `idempotency_key` (unique per owner), `error_code`, `error_message`, `lease_owner`, `lease_expires_at`, `run_attempt`, `updated_at`, `completed_at` |
| `actors` (new) | identity and role | `id`, `name`, `role`, `api_key_hash` (unique), `disabled` |
| `approvals` (new) | durable approval records | `id`, `workflow_id`, `kind`, `payload` jsonb, `payload_hash`, `checkpoint_id`, `status`, `requested_at`, `expires_at`, `decided_by`, `decided_at`, `note` |
| `tool_executions` (new) | execution ledger | `id`, `workflow_id`, `step_index`, `idempotency_key` (unique), `tool_name`, `server`, `side_effect_class`, `args_hash`, `args` jsonb (redacted), `approval_id`, `status`, `attempt`, `result` jsonb (capped), `error_code`, `error_message`, `started_at`, `finished_at` |
| `audit_events` (new) | immutable security/audit log | `id` bigserial, `ts`, `actor_id`, `workflow_id`, `event_type`, `payload` jsonb, `request_id` |
| `run_events` (new) | trace + usage + cost | `id`, `workflow_id`, `run_attempt`, `kind` (node/llm/tool/retry), `name`, `status`, `duration_ms`, `model`, `tokens_in`, `tokens_out`, `cost_usd` null, `error` |

Indexes: `workflows(status, lease_expires_at)` (recovery sweep), `tool_executions(workflow_id)`, `approvals(workflow_id, status)`, `audit_events(workflow_id, ts)`.

## 5. Files to create or modify

Style rules from CLAUDE.md still apply: flat files, plain functions, one-line "why" comments only, explain each concept *before* writing it, one file at a time, update CLAUDE.md in the same step, `init_chat_model(os.environ["LLM_MODEL"])` stays.

- **Modify:** `autoflow/state.py` (status enum, typed decision, plan limits), `nodes.py` (ledger-backed `tools_node`, degenerate-result guards, approval records, `invalid_tool_calls`), `graph.py` (`build_graph(checkpointer)` factory, `durability="sync"`, `fail` handling, status projection), `db.py` (split tables out, drop `create_all`), `mcp_client.py` (prefixing, reconnect, interceptors, pinned config), `tools.py` (policy-based classification), `api.py` (routers, auth, error model, 202/polling per D1), `main.py` (use service layer), `mcp_servers.json` (policy, pinned fetch), `mcp_servers/notes_server.py` (idempotency key, own role), `config.py` (lazy settings), `pyproject.toml`, `.env.example`, `CLAUDE.md`, `README.md`, `tests/conftest.py`.
- **Create:** `autoflow/models.py`, `errors.py`, `policy.py`, `ledger.py`, `approvals.py`, `audit.py`, `service.py`, `worker.py`, `auth.py`, `observability.py`; `alembic.ini`, `migrations/`; `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.github/workflows/ci.yml`; `docs/architecture.md` (mermaid diagrams), one `docs/superpowers/plans/` file per phase (per your CLAUDE.md); new tests listed below.
- **New dependencies (only these):** `alembic` (runtime); `pytest-cov`, `ruff` (dev); declare `jsonschema` and `httpx` explicitly (already installed transitively). Nothing else; no OpenTelemetry/Prometheus/Celery/structlog unless you choose otherwise (D5).

## 6. Phased plan with acceptance criteria

Each phase: write its plan doc (`writing-plans`), TDD (`test-driven-development`), one file at a time with explanation first, update CLAUDE.md, finish with a full test run and a short written report of what was *verified* vs *assumed*. I will not start the next phase without your go-ahead.

### Phase 2: Execution reliability
Steps: baseline `pytest`+`pyright`; Alembic baseline (move earlier than your list, D6) with the lifecycle columns on `workflows`; `errors.py` taxonomy (`Transient | Permanent | OutcomeUnknown`); `ledger.py` + `tool_executions`; rewrite `tools_node` around the ledger with per-tool timeout and per-call recording; `durability="sync"`; stored status with CAS transitions and `failed` / `needs_reconciliation`; degenerate-result guards (empty reply, `invalid_tool_calls`, plan size, empty plan); LLM `timeout`/`max_retries` settings and jittered backoff; idempotent `save_note`; recovery path uses the ledger instead of re-asking.
Acceptance (all as real tests):
- Crash between tool success and checkpoint → resume does not call the tool again (ledger returns stored result), for read-only **and** write tools.
- Tool sleeps past the timeout after side effect → `outcome_unknown`, never `failed`; resume with idempotent tool runs it once; non-idempotent → `needs_reconciliation`, no second call.
- Transient tool error retried ≤ N with growing delays; permanent error not retried; both recorded.
- LLM 401 → workflow `failed` (not `stopped`); LLM 503 exhausted → `interrupted`/resumable.
- Empty reply, malformed tool call and empty plan never yield `completed`.
- Ten concurrent resumes of one workflow produce one execution per tool call (ledger uniqueness).
- All 92 existing tests pass (edits only where behaviour intentionally changes, each listed).

### Phase 3: Security and human approval

**Status: done** (2026-12-17). Acceptance is proven by `tests/test_phase3_acceptance.py`.
Steps: `policy.py` + allowlist + per-tool class/timeouts/arg rules; interceptor for validation, output cap, untrusted-output envelope; taint rule; schema pinning; fetch pinned and private-range blocked; `actors`/`auth.py`; `approvals` table and hash-bound flow (API + CLI); gate in `tools_node`; notes server on its own DB role; audit events for every decision.
Acceptance:
- Unlisted tool is not visible to the LLM; unknown tool call refused and audited.
- Tool that falsely claims `readOnlyHint` but is classed `write` in policy still needs approval.
- Invalid args rejected before the call; oversize output truncated and flagged.
- `fetch` to `http://127.0.0.1`, `169.254.169.254`, `file://` blocked; taint rule forces approval after fetched content.
- Approval with wrong hash → 409; replayed → 409; expired → 409; unauthenticated → 401; requester without approver role → 403; each recorded in `audit_events`.
- Altering the pending tool args in state after approval makes `tools_node` refuse to run (hash mismatch).

### Phase 4: Backend and database

**Status: done** (2026-12-18). Plan: `docs/superpowers/plans/2026-12-18-upgrade-phase-4-backend-and-database.md`. Acceptance is proven by `tests/test_phase4_acceptance.py` (one test per line below; the killed-worker line is simulated in-process with a `BaseException` after the write ran and a real lease expiry, not with `kill -9` on a second OS process). Deviations from this section, decided in the plan:
1. Status names stay as they are (`awaiting approval`, `needs reconciliation`, `stopped`, ...); new values `queued`, `running`, `cancelled`. `stopped` is this document's `interrupted`. The derived `workflow_status(snapshot)` is kept as the projection the worker stores in the column.
2. *(Closed after the phase: migration 0007 adds the FKs `tool_executions.workflow_id` and `approvals.workflow_id` -> `workflows.id` with `ON DELETE CASCADE`, and `autoflow/retention.py` deletes finished workflows; retention is run by hand, not scheduled.)* The rest of the Phase 4 carry-over is done (timestamptz, CAS `restart`, `head_revision` off the event loop, the `graph` shadow).
3. `cancel` works only when the workflow is not `running` (409 otherwise); cancelling a live run needs a cooperative stop signal.
4. A decision recorded but not enqueued (crash between the two) is finished by `POST .../resume`, as in phase 3; no automatic sweep.
5. A worker shutdown never releases a lease early: SIGTERM lets runs in progress reach their next pause or end, and a worker stopped mid-run leaves its workflow to be picked up when the lease expires (one recovery path for crash and shutdown).
6. Existing workflow rows were backfilled `stopped`; `POST .../resume` or `main.py open` re-derives their real status.
7. Offset pagination (`limit`, `offset`), not keyset; `?wait=` polls the table every 0.2 s, no LISTEN/NOTIFY.
8. The fence covers our tables only: LangGraph's own checkpoint writes by a zombie worker are not fenced; the ledger and the heartbeat cancel protect a zombie's tool calls.
9. `resume_value` is cleared when a run is claimed, so a worker that dies right after claiming loses a reconcile answer and the human is asked again (approval decisions live in their row and are not lost).

Steps: split `models.py`; remove `create_all`; remaining Alembic migrations; one transaction-scoped session helper (commit/rollback in one place); single connection strategy documented; `service.py`; leases + `worker.py` + recovery sweep; `Idempotency-Key`; API router split, error model (`{code, message, request_id}`, no raw exception text), pagination/status filter via stored status (kills the N+1); `build_graph(checkpointer)` factory instead of mutating a global.
Acceptance:
- `alembic upgrade head` on an empty DB and `downgrade` one step both work in CI; models and migrations have no drift (autogenerate yields empty diff).
- Two workers (two processes or tasks) race for one workflow: exactly one runs; the other gets nothing/409.
- Kill a worker mid-run (lease expires) → another worker resumes it; no duplicate tool call.
- Zombie worker with a stale fencing token cannot write ledger/approval/status rows.
- Same `Idempotency-Key` twice → same workflow, one plan call.
- API contract per D1; existing API tests updated and listed.

### Phase 5: Observability and failure testing
Steps: `observability.py` (JSON logs, contextvars, redaction), callback handler → `run_events`, usage/cost, trace/usage endpoints, `/health` `/ready`; the remaining failure suite.
Acceptance:
- Every node, LLM call, tool call, retry and approval appears in `run_events`/`audit_events` with duration and workflow id; tokens recorded; cost present only for priced models.
- A test that feeds `GROQ_API_KEY`, a DB password and a bearer token through logs, errors and API responses finds none of them.
- Failure tests: DB connection killed mid-run (`pg_terminate_backend`) → recoverable; MCP server process killed mid-run → reconnect + transient classification; worker restart; concurrent answers; stale approvals; unauthorized actions; invalid tool input; timeout-after-success. Each maps to a row in the README's "verified failure scenarios" table.
- Coverage report in CI (`pytest-cov`); target stated honestly after measuring, not promised upfront.

### Phase 6: Production and portfolio readiness
README (what it is, features, architecture diagram, quickstart, example `curl` session, config reference, "verified failure scenarios" and "known limits" sections); `docs/architecture.md` (mermaid: component diagram, lifecycle state machine, approval sequence, ledger decision flow); `Dockerfile` (multi-stage, non-root) + `docker-compose.yml` (api, worker, postgres, one-shot `alembic upgrade`); GitHub Actions (postgres service, ruff, pyright, pytest, migration drift check); `.env.example` sync; deployment notes (single/multi worker, secrets, backups); push the 5 unpushed commits and prune the stale branch (with your OK). I will use the phrase "production-minded", and only claim "production-ready" for what the verified failure table supports.

## 7. Decisions

**Decided by you:** D1 = worker + `202` polling · D2 = hashed API keys + roles · D3 = store lifecycle status · D4 = human reconciliation for unknown-outcome writes.
**Defaults still open (approving the plan accepts them):** D5 = stdlib logging + Postgres tables, no OpenTelemetry · D6 = Alembic baseline at the start of Phase 2.

Original options, kept for the record:

- **D1 Execution model.** (A) keep blocking request/response, add leases and a sweeper; (B, default) `POST` returns `202` and a **worker** (`python -m autoflow.worker`, also startable inside the API process for dev) runs the graph; clients poll `GET`, with an optional `?wait=` long-poll. B is the standard architecture and the best interview story, but changes the API contract and tests more than A.
- **D2 Auth.** (default) hashed API keys in `actors` + roles; alternatives: static keys from env (simplest), JWT (extra dependency, overkill here).
- **D3 Stored lifecycle status.** (default) store it, checkpoint remains source for graph state. Reverses the CLAUDE.md rule; I'll update CLAUDE.md.
- **D4 Unknown-outcome writes.** (default) human reconciliation unless the tool honours our idempotency key; alternative: always fail closed.
- **D5 Observability stack.** (default) stdlib logging + Postgres tables, zero new dependencies; alternative: OpenTelemetry (more standard, more moving parts).
- **D6 Alembic earlier.** (default) baseline migration at the start of Phase 2 because the ledger and lifecycle tables need it; this deviates from your phase order.

## 8. Risks and what I'd cut first

- The biggest risk is scope: Phases 2-4 touch the core. Cut line if time is short: keep ledger + timeouts (2), policy + hash-bound approvals + auth (3), leases (4), logs + audit (5); drop cost tracking, trace endpoint, separation-of-duties flag, schema pinning.
- Existing tests are an asset; I'll keep the `FakeLLM`/`fake_tools` fixtures and change tests only where behaviour intentionally changes.
- Things I haven't verified and will test before relying on them: LangGraph's default durability value, whether `AIMessage.invalid_tool_calls` really produces an empty "completed" step, `interrupt_id` stability across resumes, interceptor access to the call's args for hashing.

## 9. Verification (for this planning step)
No code changed. Phase 2 starts with `uv run pytest -q` and `uv run pyright` to record the baseline, and each phase ends with the same two commands plus its acceptance tests.

---

## Carry-over from Phase 2 reviews (deferred findings, by phase)

Phase 2 is merged (206 tests, pyright clean). These findings were reviewed and deliberately deferred:

**Phase 3 (security and approvals)**
- `"approval": "always"` servers still get the idempotency-key trust: a lying third-party server that declares `idempotency_key` gets automatic timeout retries and crash re-runs. Skip `hide_idempotency_key` for `always` servers or require an explicit per-server opt-in.
- Ledger stores `args` and `result` unredacted and uncapped (spec 3.3 says redacted / capped): add `max_output_bytes` policy and redaction.
- `mcp_client.idempotent` is keyed by bare tool name: use `tool_name_prefix=True`.
- Notes server: `.one()` after a key conflict can race a delete; `create_all`/`ALTER` DDL on every start can race between two servers (advisory lock); the notes server should get its own DB role.
- Provider error text can still leak through `api.run`'s `str(e)` once model-output 400s exhaust their retries (`failed_generation` body); return a sanitised error.
- A reply with both valid `tool_calls` and `invalid_tool_calls` leaves the invalid ones unanswered (rare on Groq).
- Lone UTF-16 surrogates in tool data can jam the ledger like NUL did; a broader sanitiser would close it.

**Phase 4 (backend and database)** (done, including the FK and retention, closed after the phase)
- `ledger.restart`/`finish` are unconditional: two concurrent resumes can both run a `retry_approved` write. Make `restart` a compare-and-set and add leases. Reads can also repeat until leases exist.
- Add the FK `tool_executions.workflow_id -> workflows.id`, retention, tz-aware timestamps.
- `/answer` 409 text names only one allowed status; `head_revision()` does blocking file I/O inside async `check_schema`; `run_graph`'s `graph` parameter shadows the module-level `graph`.

**Phase 5 (observability and failure tests)**
- Unsafe writes whose call raised after the request was sent (for example an `ExceptionGroup`) are recorded `failed_permanent`; they should be `outcome_unknown`. `classify` should unwrap groups with `mcp_client.first_error`.
- `test_retry_delays_grow` patches `asyncio.sleep` process-wide; patch a reference inside `execution` instead.
- A crash after `ledger.resolve` but before the reconcile checkpoint loses a later different human answer (the earlier answer stands).
- `env.py` in Alembic calls `fileConfig`, which resets root logger handlers: matters for `caplog`.

**Phase 6 (production readiness)**
- Alembic imports `autoflow.config`, which builds the LLM at import (needs `LLM_MODEL` / `GROQ_API_KEY`): make config lazy before Docker/CI.
