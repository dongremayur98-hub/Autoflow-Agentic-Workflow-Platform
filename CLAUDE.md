# Autoflow: Agentic Workflow Platform

An AI platform that takes a business request, plans it, gets human approval, and runs multi-step workflows with tools. Stack: Python 3.12, LangChain (LLM layer), LangGraph (orchestration, state, human approval), MCP (external tools), FastAPI (API), PostgreSQL (persistence).

## Working with the user
- The user is learning while building. Explain each concept, and which course pattern it mirrors, **before** writing code. Write one file at a time.
- Keep comments to a minimum. Comment only a non-obvious *why* in one line; never restate what the code does. Explanations go in the chat, not in the code.
- **Keep the docs current.** After every change that adds or alters a convention, command, dependency, file in the layout, tool or plugin, or finishes a phase, update the docs in the same step: CLAUDE.md for conventions, layout, commands, dependencies, plugins and phases; the matching file in `docs/reference/` for module-level behaviour. Keep CLAUDE.md short; put detail in the reference files.
- Code style follows https://github.com/techsimpluslearning/langgraph_course_2026: flat, readable files; a Pydantic state class; nodes as plain functions that return partial dicts; graph wiring written out with `add_node`, `add_edge` and `add_conditional_edges`. No clever abstractions.

## Conventions
- **LLM:** always use `init_chat_model(os.environ["LLM_MODEL"])` from `langchain.chat_models`. Never hard-code a provider class like `ChatGroq`. `LLM_MODEL` is `provider:model`; the default is `groq:openai/gpt-oss-20b`.
- **Structured output:** `llm.with_structured_output(Model, method="json_schema")`. Groq's default tool-calling mode can return `None` with gpt-oss. Check for `None` with an `if`, not `assert`.
- **Config:** read secrets and settings from `.env` with python-dotenv. Keep `.env.example` in sync when adding a variable.
- **DB:** SQLAlchemy 2.x with the psycopg 3 driver. `DATABASE_URL` in `.env` is `postgresql://...`; change it to `postgresql+psycopg://` for SQLAlchemy.
- **No side effects at import:** importing a module must not create tables, seed data, open connections, start MCP servers, or start an `input()` loop.
- **Async everywhere:** db, nodes, graph calls (`ainvoke`/`aget_state`), API endpoints and the CLI (`asyncio.run`). Never call blocking I/O from async code.
- **The graph is built by a factory:** `build_graph(checkpointer)` in `autoflow/graph.py` compiles the module-level `builder` (there is no module-level compiled graph). Each entry point builds its own once at startup, `graph = build_graph(await init_db())`, and passes it down: `main.py` as an argument (`drive`, `new`, `open_workflow`; `history` needs none), the API on `app.state.graph` (read by endpoints through the `get_graph` dependency).
- Every workflow uses its own `thread_id` (the workflow id). Never hard-code one.

## Layout (target)
```
autoflow/  __init__.py config.py worker.py service.py nul.py workflows.py models.py approvals.py auth.py policy.py state.py prompts.py nodes.py graph.py tools.py mcp_client.py db.py ledger.py audit.py execution.py retention.py
autoflow/api/  __init__.py (app, lifespan, request ids, error handlers) deps.py (auth, roles, visibility, get_graph) schemas.py routes.py
mcp_servers/notes_server.py   # our MCP server (standalone: never imports autoflow)
mcp_servers.json              # which MCP servers to start; adding one needs no code change
main.py    # CLI entry point
alembic.ini  migrations/   # schema migrations: env.py, versions/0001_baseline.py 0002_tool_executions.py 0003_audit_events.py 0004_actors.py 0005_approvals.py 0006_workflow_lifecycle.py 0007_workflow_foreign_keys.py
tests/     conftest.py (env vars, FakeLLM, `fake`, `fake_tools`, `ledger_tools`, `database`, `app_graph`, `worker`, `anyio_backend`) helpers.py (`answer_pending`) test_graph.py test_db.py test_migrations.py test_ledger.py test_audit.py test_execution.py test_main.py test_api.py test_tools.py test_notes_server.py test_approvals.py test_auth.py test_policy.py test_workflows.py test_leases.py test_fencing.py test_service.py test_worker.py test_retention.py test_phase3_acceptance.py test_phase4_acceptance.py (one end-to-end test per acceptance line of that phase)
docs/reference/   # detailed module docs (see Reference docs below)
docs/superpowers/specs/   # design docs
docs/superpowers/plans/   # one plan per phase
```
Built so far: everything in the layout above, including upgrade phase 4 (backend and database).

## Runtime model (phase 4)
- **Status is stored.** `workflows.status` (`queued`, `running`, `awaiting approval`, `needs reconciliation`, `stopped`, `failed`, `rejected`, `completed`, `cancelled`) is the source for lists and API status; the worker fills it from `workflow_status(snapshot)` (the projection) when a run ends. The checkpoint stays the source for graph state (plan, results, pending interrupt). Every status change is a compare-and-set (`UPDATE ... WHERE status IN allowed_from`).
- **Workers run graphs, requests don't.** The API and the CLI's decisions record intent and enqueue; a worker claims the workflow with a lease (`lease_owner`, `lease_expires_at`, heartbeat every `LEASE_TTL_SECONDS / 3`) and `run_attempt` as the fencing token. Ledger, approval and status writes of a run check the fence, so a worker whose lease was taken over writes nothing. A dead worker's workflow is taken over when its lease expires. Coordination lives in Postgres (row locks, CAS, leases), not in a process, so several worker processes and API processes can share one database; the old in-process `running` set, `claim` lock and single-uvicorn-worker limit are gone. Detail: [workflow-runtime.md](docs/reference/workflow-runtime.md).
- **Config (`.env`, read at call time through `autoflow.config`):** `DB_POOL_SIZE` (5, per pool; a process uses at most `2 * DB_POOL_SIZE` connections), `LEASE_TTL_SECONDS` (60), `WORKER_POLL_SECONDS` (1), `WORKER_CONCURRENCY` (2 loops per process), `RUN_EMBEDDED_WORKER` (`1`: the API process also runs workers; `0`: run `python -m autoflow.worker` separately).
- **API contract:** `POST /workflows` returns **202** with the `queued` workflow; an optional `Idempotency-Key` header makes a retry return **200** with the same workflow (409 if the body differs). Poll `GET /workflows/{id}?wait=<0..30>`. Approve, reconcile, resume and `POST /workflows/{id}/cancel` also return 202 and enqueue. Every error body is `{"code", "message", "request_id"}`, never raw exception text. Detail: [api.md](docs/reference/api.md).

## Reference docs (read the one you need; they are not loaded automatically)
- [Graph and call checks](docs/reference/graph.md): the LangGraph nodes, routing, approvals-as-rows, execution gate, outcomes/status, retries, call policy checks.
- [Persistence](docs/reference/persistence.md): Alembic, db sessions, connection pools, checkpoints, recovery of stopped workflows.
- [Workflow runtime: store, leases, fencing, service, worker](docs/reference/workflow-runtime.md): the workflows table lifecycle, claims and leases, fenced writes, run_claimed, worker loops.
- [Tools and execution](docs/reference/tools-and-execution.md): the tool ledger, execute_call, timeouts/retries, MCP servers, tool policy and schema pinning.
- [Security and approvals](docs/reference/security-and-approvals.md): audit events, approval rows, actors and API keys.
- [API](docs/reference/api.md): endpoints, error model, auth and roles, the 202 contract, lifespan.
- [Testing](docs/reference/testing.md): fixtures, helpers, how API/graph/DB tests are written.
- [Known limits](docs/reference/known-limits.md): accepted gaps and caveats.

## Commands
- Install a dependency: `uv add <pkg>`
- Migrate the database: `uv run alembic upgrade head` (`alembic.ini` uses `%(here)s`, so `alembic -c <path>/alembic.ini` works from any directory) (run it first on a new or behind database) · new migration: `uv run alembic revision --autogenerate -m "..."`
- Run the CLI: `uv run python main.py` (new workflow) · `main.py history` · `main.py open <id>` (runs through `service.run_now` with owner `cli-<pid>`, so it holds a lease like a worker: a `running` workflow with a live lease prints `Workflow is running (owner <x>); try again later.` and exits, one with an expired lease is taken over; on a `stopped` workflow it asks "Resume?" first, then continues; Ctrl-C releases the lease and leaves it `stopped`; `history` reads the stored status from the table; on `needs reconciliation` it lists the calls and asks `retry / skip / done <what the result was>`)
- Run the API: `uv run uvicorn autoflow.api:app --reload`, then open http://127.0.0.1:8000/docs (every request needs `Authorization: Bearer <key>`; make a key with `uv run python -m autoflow.auth create <name> <role>`). With `RUN_EMBEDDED_WORKER=1` (default) it also runs the workers; with `0` start them separately. `POST /workflows` returns 202; poll `GET /workflows/{id}?wait=10`.
- Delete finished workflows older than N days (workflow row, ledger, approvals, checkpoints; `audit_events` is kept): `uv run python -m autoflow.retention <days>`
- Run a worker on its own: `uv run python -m autoflow.worker` (connects the MCP servers, runs `WORKER_CONCURRENCY` loops until SIGINT/SIGTERM; start as many processes as you like)
- Print the pins for `mcp_servers.json` after a deliberate server upgrade: `uv run python -m autoflow.policy hashes`
- MCP servers start automatically with `new`, `open` and the API; the fetch server needs `uvx` (ships with uv) and network on first run.
- Tests: `uv run pytest`
- Type check: `uv run pyright`
- Postgres (Homebrew): `brew services start|stop postgresql@16`; database `autoflow`; test database `autoflow_test` (`createdb autoflow_test` once)

## Dependencies
- Runtime: alembic, jsonschema, langchain, langgraph, langchain-groq, pydantic, python-dotenv, sqlalchemy[asyncio], psycopg[binary,pool], langgraph-checkpoint-postgres, fastapi, uvicorn, mcp (1.x), langchain-mcp-adapters
- Dev: pytest, pyright (configured under `[tool.pyright]` in pyproject.toml to use `.venv`); httpx and anyio come in transitively

## Claude Code plugins (project scope, in `.claude/settings.json`)
- **context7:** look up current LangChain/LangGraph/FastAPI docs before writing code against them; these APIs change often.
- **superpowers:** installed, but skills are invoked only when the task needs them (see Superpowers Plugin Rules below).
- **pyright-lsp:** live type checking; needs `pyright-langserver` on PATH (installed with `uv tool install pyright`).
- Decided against: ECC (everything-claude-code). It is too large and overlaps with superpowers.

## Phases
0 setup ✅ · 1 core graph in the CLI (plan → approve → execute) ✅ · 2 Postgres checkpointer + history ✅ · 3 FastAPI ✅ · 4 MCP tools ✅ · 5 retries and recovery ✅ · 6 tests and logging (superseded by roadmap phases 3 to 6) · upgrade phase 2 (execution reliability) ✅ · upgrade phase 3 (security and approvals) ✅ · upgrade phase 4 (backend and database) ✅

Upgrade roadmap (reliability, security, approvals, backend, observability, portfolio): `docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md`. Upgrade phase 2 (execution reliability) is done; its plan is `docs/superpowers/plans/2026-12-17-upgrade-phase-2-execution-reliability.md`. Upgrade phase 3 (security and approvals) is done; its plan is `docs/superpowers/plans/2026-12-17-upgrade-phase-3-security-and-approvals.md` and `tests/test_phase3_acceptance.py` proves each acceptance line. Not done in phase 3 (listed as non-goals): notes server on its own DB role, `tool_name_prefix`, separation of duties. Upgrade phase 4 (backend and database) is done; its plan is `docs/superpowers/plans/2026-12-18-upgrade-phase-4-backend-and-database.md`, `tests/test_phase4_acceptance.py` proves each acceptance line, and its deviations are listed in the roadmap's Phase 4 section and in [known-limits.md](docs/reference/known-limits.md). Next: roadmap phases 5 and 6 (observability, production readiness).

## Status
End of phase 4: branch `phase-4-backend` (HEAD `dd01f8d`), 510 tests passing, `uv run pyright` 0 errors. Not yet merged or pushed. Manual check still to do by hand (needs a real LLM key): run `python -m autoflow.worker` and `RUN_EMBEDDED_WORKER=0 uvicorn autoflow.api:app`, create a workflow with `curl` and an `Idempotency-Key`, `kill -9` the worker mid-run, start another and see it finish after the lease expires. The dev database `autoflow` must be migrated first (`uv run alembic upgrade head`).

## Subagent Usage Rules
- `CLAUDE_CODE_SUBAGENT_MODEL=sonnet` (in `.claude/settings.json`) is the default model for subagents. It is a default, not a lock: pass `model` per call when a task needs another (Haiku for simple search, a stronger model for hard review). No project agents exist in `.claude/agents/`.
- Do not spawn subagents for simple questions, single-file edits, small bug fixes, or sequential work. Work directly.
- Use a subagent only for independent parallel tasks, extensive read-only exploration (Explore), or a specialized review. Prefer one; use several only when parallel execution clearly helps. Avoid nested subagents.
- Do not delegate just to appear thorough: each spawn starts cold and costs usage.

## Superpowers Plugin Rules
- `writing-plans`: only for complex features or multi-file changes (a new phase qualifies; a small fix does not).
- `test-driven-development`: for significant behavior changes. Bug fixes and small tweaks still get a test, without the full skill.
- `systematic-debugging`: for non-obvious bugs and repeated failures.
- `brainstorming`: only when exploring architectural alternatives.
- `executing-plans`: only when executing an existing implementation plan.
- Do not invoke skills for trivial tasks, and do not chain several skills automatically.
