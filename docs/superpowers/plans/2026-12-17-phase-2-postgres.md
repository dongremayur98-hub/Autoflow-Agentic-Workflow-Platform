# Phase 2: Postgres Checkpointer + History — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Workflows survive a restart. You can quit while a plan is waiting for approval, list past workflows, and open any one to continue it or read its results.

**Architecture:**
- The graph's checkpointer becomes LangGraph's `PostgresSaver`. It sits on a psycopg `ConnectionPool` that is created closed, so importing stays side-effect free, and is opened by the entry point.
- A small SQLAlchemy `workflows` table (id = thread_id, request, created_at) is the index of runs.
- Status isn't stored. It's derived from the checkpoint with `graph.get_state(config)`, so the checkpointer stays the single source of truth.

**Tech Stack:** langgraph-checkpoint-postgres (`PostgresSaver`), psycopg 3 + psycopg_pool, SQLAlchemy 2.x, PostgreSQL 16 (Homebrew), pytest.

**Spec:** `CLAUDE.md` ("2 Postgres checkpointer + history"; DB, no-side-effects, graph-built-once and thread_id conventions).

## Global Constraints

- SQLAlchemy uses `postgresql+psycopg://`; `DATABASE_URL` in `.env` stays `postgresql://...` (the psycopg pool uses it as is).
- No side effects at import: no connections opened, no tables created on import. `init_db()` does that and only entry points call it.
- The graph is compiled once in `autoflow/graph.py`; `builder` is exported so tests can compile it with `InMemorySaver`.
- `thread_id` == workflow id == `workflows.id` (`uuid4().hex`).
- Tests never touch the dev database: `tests/conftest.py` forces `DATABASE_URL=postgresql://localhost:5432/autoflow_test`.
- Pool kwargs required by PostgresSaver: `autocommit=True`, `row_factory=dict_row`, `prepare_threshold=0`.

## Review Focus

1. **Quit while waiting for approval, then reopen in a new process:** the plan is still there and "yes" runs it. Tested in Task 2 with a second, fresh `PostgresSaver`.
2. **LLM fails mid-execution:** status is `"stopped"`, not `"completed"`. Tested in Task 2.
3. **`open` with an unknown id:** prints "No workflow with that id." and doesn't crash. Tested via `workflow_status` returning `"not found"` (Task 2) plus a manual check (Task 3).
4. **Running the CLI twice (`init_db()` twice):** no error. Tested in Task 1.
5. **Postgres not running:** a one-line message naming `brew services start postgresql@16` within ~5 s, not a 30 s hang with a traceback. Manual check in Task 3.

---

### Task 1: Database module and test database

**Files:**
- Modify: `pyproject.toml` (`uv add "psycopg[binary,pool]" langgraph-checkpoint-postgres`)
- Modify: `autoflow/config.py`: add `DATABASE_URL = os.environ["DATABASE_URL"]`
- Create: `autoflow/db.py`
- Modify: `tests/conftest.py`: force `os.environ["DATABASE_URL"]` to the test DB, and move `FakeLLM`/`FakePlanner` plus the `fake` fixture here from `tests/test_graph.py`.
- Test: `tests/test_db.py`

**Interfaces:**
- Produces (in `autoflow/db.py`):
  - `engine`: `create_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))`.
  - `pool`: `ConnectionPool(DATABASE_URL, open=False, kwargs={...3 pool kwargs...})`.
  - `checkpointer`: `PostgresSaver(pool)`.
  - `class Workflow(Base)`, with table `workflows`: `id: Mapped[str]` primary key, `request: Mapped[str]` (`Text`), `created_at: Mapped[datetime]` (`server_default=func.now()`).
  - `init_db() -> None`: `pool.open(wait=True, timeout=5)`, then `checkpointer.setup()`, then `Base.metadata.create_all(engine)`. It must be safe to call twice.
  - `add_workflow(workflow_id: str, request: str) -> None`.
  - `list_workflows(limit: int = 20) -> list[Workflow]`: newest first. Use `Session(engine, expire_on_commit=False)` so the rows stay readable after the session closes.

- [ ] **Step 1:** Run `createdb autoflow_test`, then `uv add "psycopg[binary,pool]" langgraph-checkpoint-postgres`.
- [ ] **Step 2: Write failing tests** in `tests/test_db.py`. Use a module fixture that calls `init_db()` and closes `pool` at the end, and runs `TRUNCATE workflows` before each test.

```python
def test_init_db_twice_is_safe():
    init_db()  # fixture already called it once

def test_list_workflows_newest_first():
    add_workflow("w1", "first"); add_workflow("w2", "second")
    assert [w.id for w in list_workflows()] == ["w2", "w1"]
    assert list_workflows()[0].request == "second"

def test_list_workflows_respects_limit():
    for i in range(3): add_workflow(f"w{i}", "r")
    assert len(list_workflows(limit=2)) == 2

def test_tests_use_test_database():
    assert DATABASE_URL.endswith("/autoflow_test")
```

- [ ] **Step 3:** Run `uv run pytest -q`. Expected: `test_db.py` fails with `ModuleNotFoundError: autoflow.db`, and the 7 graph tests still pass after the fake moved to conftest.
- [ ] **Step 4:** Implement `config.DATABASE_URL` and `autoflow/db.py`. If `pool.open()` on an already-open pool raises, guard it with `if pool.closed:`.
- [ ] **Step 5:** Run `uv run pytest -q` and `uv run pyright`. Expected: all pass, 0 errors. Run `psql -d autoflow -c '\dt'` and expect "Did not find any relations", which proves the tests didn't touch the dev DB.
- [ ] **Step 6:** Commit: `feat: add Postgres pool, checkpointer and workflows table`

### Task 2: Graph on Postgres, workflow status

**Files:**
- Modify: `autoflow/graph.py`
- Modify: `tests/test_graph.py`: a `graph` fixture compiles `builder` with `InMemorySaver()`, and tests use it in place of the module graph.
- Test: `tests/test_graph.py` (status tests), `tests/test_db.py` (restart test)

**Interfaces:**
- Consumes: `checkpointer`, `pool`, `init_db` from Task 1.
- Produces (in `autoflow/graph.py`):
  - `builder` (unchanged).
  - `graph = builder.compile(checkpointer=checkpointer)`.
  - `workflow_status(snapshot: StateSnapshot) -> str`, one of `"not found" | "awaiting approval" | "stopped" | "rejected" | "completed"`. The checks run in that order:
    - no `snapshot.values` → `"not found"`
    - `snapshot.interrupts` → `"awaiting approval"`
    - `snapshot.next` → `"stopped"`
    - `decision == "reject"` → `"rejected"`
    - otherwise → `"completed"`

- [ ] **Step 1: Write failing tests**:

```python
# test_graph.py (in-memory graph fixture)
def test_status_awaiting_then_completed(fake, graph):
    config, _ = start(graph, "do x")
    assert workflow_status(graph.get_state(config)) == "awaiting approval"
    graph.invoke(Command(resume="yes"), config)
    assert workflow_status(graph.get_state(config)) == "completed"

def test_status_rejected(fake, graph): ...       # resume "no" → "rejected"

def test_status_not_found(graph):
    assert workflow_status(graph.get_state({"configurable": {"thread_id": "nope"}})) == "not found"

def test_status_stopped_when_step_fails(fake, graph):
    fake.fail_on_step = True                      # FakeLLM.invoke raises RuntimeError
    config, _ = start(graph, "do x")
    with pytest.raises(RuntimeError): graph.invoke(Command(resume="yes"), config)
    assert workflow_status(graph.get_state(config)) == "stopped"

# test_db.py
def test_paused_workflow_survives_restart(fake):
    config = {"configurable": {"thread_id": uuid4().hex}}
    graph.invoke(WorkflowState(request="do x"), config)          # autoflow.graph.graph on Postgres
    with PostgresSaver.from_conn_string(DATABASE_URL) as fresh:  # a new connection, nothing shared in memory
        g2 = builder.compile(checkpointer=fresh)
        assert workflow_status(g2.get_state(config)) == "awaiting approval"
        assert len(g2.invoke(Command(resume="yes"), config)["results"]) == 2
```

- [ ] **Step 2:** Run `uv run pytest -q`. Expected: FAIL with `ImportError: workflow_status`.
- [ ] **Step 3:** Implement the `graph.py` changes and add `fail_on_step` to `FakeLLM` in conftest.
- [ ] **Step 4:** Run `uv run pytest -q` and `uv run pyright`. Expected: all pass, 0 errors.
- [ ] **Step 5:** Commit: `feat: persist graph state in Postgres and derive workflow status`

### Task 3: CLI commands and docs

**Files:**
- Modify: `main.py`
- Modify: `CLAUDE.md`. Update:
  - Dependencies: `psycopg[binary,pool]`, `langgraph-checkpoint-postgres`.
  - Commands: `createdb autoflow_test`, `main.py history`, `main.py open <id>`.
  - Testing: tests need Postgres running and the `autoflow_test` DB.
  - Phases: 2 ✅.
  - "Built so far": add `db.py`.

**Interfaces:**
- Consumes: `graph`, `workflow_status`, `init_db`, `pool`, `add_workflow`, `list_workflows`.
- Produces: the CLI.
  - `uv run python main.py` starts a new workflow.
  - `uv run python main.py history` lists past workflows.
  - `uv run python main.py open <id>` reopens one.

- [ ] **Step 1:** Rewrite `main.py` around one shared function, `drive(config)`. It reads `graph.get_state(config)`, and while `snapshot.interrupts` is non-empty it shows the plan, asks, resumes, and re-reads the state. This is the course's `get_state(config)` pattern. Then it prints the outcome by status.
  - **Ctrl-C/Ctrl-D:** catch `KeyboardInterrupt`/`EOFError` and print `Saved. Continue with: uv run python main.py open <id>`.
  - **`new`:** ask for the request, `add_workflow(id, request)`, `graph.invoke(...)`, then `drive`.
  - **`history`:** one line per workflow: id, created_at (`%Y-%m-%d %H:%M`), status, and the request cut to 60 chars.
  - **`open <id>`:** prints "No workflow with that id." when the status is `"not found"`; otherwise `drive`.
  - **`main()`:** calls `init_db()`; if `PoolTimeout` is raised, print `Can't reach Postgres. Start it with: brew services start postgresql@16` and exit 1. Dispatch on `sys.argv`, with `pool.close()` in `finally`.
- [ ] **Step 2: Manual run** (real Groq, dev DB):
  1. `main.py` with a request, then Ctrl-C at the approval prompt. Expect the "Saved" line.
  2. `main.py history`. Expect it listed as `awaiting approval`.
  3. `main.py open <id>`, then `yes`. Expect results to print.
  4. `history` again. Expect `completed`.
  5. `main.py open nope`. Expect "No workflow with that id."
  6. `brew services stop postgresql@16`, run `main.py`, and expect the Postgres message within ~5 s. Then restart Postgres.
- [ ] **Step 3:** Update `CLAUDE.md` as listed above.
- [ ] **Step 4:** Commit: `feat: CLI history and open commands`

**Out of scope:** resuming a `"stopped"` workflow (Phase 5: retries and recovery), API (Phase 3), pruning old checkpoints, Phase 1's deferred minors other than Ctrl-C.
