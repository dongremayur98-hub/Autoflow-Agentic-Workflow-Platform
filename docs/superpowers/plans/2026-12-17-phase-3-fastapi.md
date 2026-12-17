# Phase 3: FastAPI — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Everything the CLI can do is also available over HTTP, for a web UI later: start a workflow and get its plan, answer the approval, read one workflow, list all workflows.

**Architecture:**
- `autoflow/api.py` imports the graph that `autoflow/graph.py` already compiles. No second graph and no new state.
- Endpoints are plain `def` functions, which FastAPI runs in a threadpool, so the synchronous graph and `PostgresSaver` stay unchanged.
- A request blocks until the graph pauses or ends. Approving a plan therefore returns only after every step has run. That was a deliberate choice: the code stays simple, and the UI can show a spinner.
- A lifespan handler calls `init_db()` at startup and `pool.close()` at shutdown.
- Status is still derived with `workflow_status(graph.get_state(config))`. It is never stored.

**Tech Stack:** FastAPI, uvicorn, Pydantic request/response models, FastAPI `TestClient`, plus the existing LangGraph and Postgres setup.

**Spec:** `CLAUDE.md` ("3 FastAPI"; graph-built-once, thread_id and no-side-effects conventions) and the decisions in this conversation: the API will serve a web UI later, and endpoints are synchronous.

## Global Constraints

- `api.py` imports `graph` from `autoflow/graph.py`; it never compiles its own.
- No side effects at import: importing `autoflow.api` opens no connections. Only the lifespan does.
- Each workflow's id is `uuid4().hex`, which is also its `thread_id` and its `workflows.id`.
- Approval answers mean the same as in the CLI: `yes`/`y` runs the plan, `no`/`n` ends it, and any other text is feedback.
- Tests use the `fake` LLM fixture and the `autoflow_test` database. They never call a real LLM.
- Code style: flat module, Pydantic models, minimal comments.

## Review Focus

1. **Answer for an unknown id** → `404`. Tested in Task 2.
2. **Answer for a workflow that isn't awaiting approval** (completed, rejected or stopped) → `409`, and the graph is not touched. Tested in Task 2.
3. **Empty or whitespace-only `request` or `answer`** → `422` from validation, and no workflow is created. Tested in Tasks 1 and 2.
4. **LLM error during planning or execution** → `200` with `status: "stopped"` and the message in `error`, not a `500` with a traceback. Tested in Tasks 1 and 2.
5. **Uvicorn started while Postgres is down** → it fails at startup with the `OperationalError`, not on the first request. Manual check in Task 3.

---

### Task 1: App, lifespan, create and read a workflow

**Files:**
- Modify: `pyproject.toml` (`uv add fastapi uvicorn`. If `from fastapi.testclient import TestClient` then fails on a missing package, `uv add --dev` the package it names.)
- Modify: `autoflow/graph.py`: move `config_for` here from `main.py`.
- Modify: `main.py`: import `config_for` from `autoflow.graph`.
- Modify: `tests/conftest.py`: add a session-scoped `database` fixture that calls `init_db()`, yields, then calls `pool.close()`. A psycopg pool can't be reopened after `close()`, so only this fixture may close it.
- Modify: `tests/test_db.py`: remove its module-scoped `database` fixture and use the conftest one. Keep the `TRUNCATE workflows` fixture.
- Create: `autoflow/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Produces in `autoflow/graph.py`: `config_for(workflow_id: str) -> RunnableConfig`.
- Produces in `autoflow/api.py`:
  - `NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]`
  - `class NewWorkflow(BaseModel)` with `request: NonEmpty`.
  - `class WorkflowOut(BaseModel)` with `id: str`, `request: str`, `status: str`, `plan: list[str]`, `results: list[str]` and `error: str | None = None`.
  - `workflow_out(workflow_id: str, error: str | None = None) -> WorkflowOut`, built from `graph.get_state(config_for(workflow_id))`. `plan` and `results` default to `[]`.
  - `run(workflow_id: str, payload: WorkflowState | Command) -> WorkflowOut`: calls `graph.invoke`, catches `Exception`, and returns `workflow_out(workflow_id, error=str(e))`.
  - `lifespan(app)`: an `@asynccontextmanager` that runs `init_db()`, yields, then runs `pool.close()`.
  - `app = FastAPI(title="Autoflow", lifespan=lifespan)`
  - `POST /workflows`, status `201`, takes `NewWorkflow` and returns `WorkflowOut`. It calls `add_workflow` and then `run(id, WorkflowState(request=...))`.
  - `GET /workflows/{workflow_id}` → `WorkflowOut`, or `404` with `{"detail": "Workflow not found"}` when the status is `"not found"`.
- Test client: tests use `client = TestClient(app)` without the `with` statement, so the lifespan does not run. The session `database` fixture opens the database instead.

- [ ] **Step 1: Write failing tests** in `tests/test_api.py`. Use an autouse fixture that depends on `database` and truncates `workflows`, and a module-level `client = TestClient(app)`.

```python
def test_create_returns_plan_awaiting_approval(fake):
    r = client.post("/workflows", json={"request": "do x"})
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "awaiting approval"
    assert body["plan"] == ["research the market", "write the memo"]
    assert body["results"] == [] and body["error"] is None
    assert client.get(f"/workflows/{body['id']}").json() == body

def test_create_rejects_blank_request(fake):
    assert client.post("/workflows", json={"request": "   "}).status_code == 422
    assert list_workflows() == []

def test_planner_failure_is_reported_not_500(fake):
    fake.steps = None
    r = client.post("/workflows", json={"request": "do x"})
    assert r.status_code == 201
    assert r.json()["status"] == "stopped"
    assert "no plan" in r.json()["error"]

def test_get_unknown_workflow_is_404():
    r = client.get("/workflows/nope")
    assert r.status_code == 404 and r.json() == {"detail": "Workflow not found"}
```

- [ ] **Step 2:** Run `uv run pytest tests/test_api.py -v`. Expected: it fails because `autoflow.api` doesn't exist.
- [ ] **Step 3:** Add the dependencies, move `config_for`, make the fixture changes, and implement `autoflow/api.py` as specified in the interfaces above.
- [ ] **Step 4:** Run `uv run pytest` and `uv run pyright`. Expected: every test passes, including the existing `test_db.py` and `test_main.py` tests, and pyright reports 0 errors.
- [ ] **Step 5: Commit:** `feat: FastAPI app to create and read workflows`

### Task 2: Answer the approval

**Files:**
- Modify: `autoflow/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `run`, `workflow_out`, `WorkflowOut`, `NonEmpty` and `config_for` from Task 1.
- Produces:
  - `class Answer(BaseModel)` with `answer: NonEmpty`.
  - `POST /workflows/{workflow_id}/answer` takes `Answer` and returns `WorkflowOut`. It returns `404` for an unknown id. It returns `409` with `{"detail": "Workflow is <status>, not awaiting approval"}` when the status isn't `"awaiting approval"`. Otherwise it returns `run(id, Command(resume=answer))`.

- [ ] **Step 1: Write failing tests.** Each one starts with `wid = client.post("/workflows", json={"request": "do x"}).json()["id"]`.

```python
def test_yes_runs_every_step(fake):
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert r.json()["status"] == "completed"
    assert r.json()["results"] == ["result 1", "result 2"]

def test_no_rejects(fake):
    assert client.post(f"/workflows/{wid}/answer", json={"answer": "n"}).json()["status"] == "rejected"

def test_feedback_replans_and_waits_again(fake):
    fake.steps = ["new step"]
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "shorter please"})
    assert r.json()["status"] == "awaiting approval" and r.json()["plan"] == ["new step"]
    assert "shorter please" in fake.plan_prompts[-1]

def test_answer_after_completion_is_409(fake):
    client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert r.status_code == 409
    assert r.json() == {"detail": "Workflow is completed, not awaiting approval"}

def test_answer_unknown_workflow_is_404(fake):
    assert client.post("/workflows/nope/answer", json={"answer": "yes"}).status_code == 404

def test_blank_answer_is_422(fake):
    assert client.post(f"/workflows/{wid}/answer", json={"answer": " "}).status_code == 422

def test_llm_error_mid_execution_is_reported(fake):
    fake.fail_on_step = RuntimeError
    r = client.post(f"/workflows/{wid}/answer", json={"answer": "yes"})
    assert r.status_code == 200
    assert r.json()["status"] == "stopped" and r.json()["error"] == "LLM unavailable"
```

- [ ] **Step 2:** Run `uv run pytest tests/test_api.py -v`. Expected: the new tests fail with a 404 or 405 from the missing route.
- [ ] **Step 3:** Implement `Answer` and the `answer` endpoint.
- [ ] **Step 4:** Run `uv run pytest` and `uv run pyright`. Expected: every test passes and pyright reports 0 errors.
- [ ] **Step 5: Commit:** `feat: answer workflow approval over the API`

### Task 3: List workflows, run it for real, and update the docs

**Files:**
- Modify: `autoflow/api.py`
- Modify: `CLAUDE.md`: in "Built so far", add `api`. Add `fastapi` and `uvicorn` to Dependencies. Add an API section that lists the four endpoints and says requests are synchronous. Note under Testing that the session `database` fixture is the only code that closes the pool. Mark phase 3 ✅.
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `list_workflows` from `autoflow/db.py`, plus `workflow_status` and `config_for` from `autoflow/graph.py`.
- Produces:
  - `class WorkflowSummary(BaseModel)` with `id: str`, `request: str`, `status: str` and `created_at: datetime`.
  - `GET /workflows` → `list[WorkflowSummary]`, newest first, with `list_workflows()`'s default limit of 20.

- [ ] **Step 1: Write failing test**

```python
def test_list_newest_first_with_status(fake):
    first = client.post("/workflows", json={"request": "first"}).json()["id"]
    second = client.post("/workflows", json={"request": "second"}).json()["id"]
    client.post(f"/workflows/{first}/answer", json={"answer": "yes"})
    rows = client.get("/workflows").json()
    assert [(w["id"], w["status"]) for w in rows] == [(second, "awaiting approval"), (first, "completed")]
```

- [ ] **Step 2:** Run `uv run pytest tests/test_api.py -v`. Expected: the new test fails with `405`.
- [ ] **Step 3:** Implement `WorkflowSummary` and `GET /workflows`.
- [ ] **Step 4:** Run `uv run pytest` and `uv run pyright`. Expected: every test passes and pyright reports 0 errors.
- [ ] **Step 5: Manual check.** Run `uv run uvicorn autoflow.api:app --reload` and open `http://127.0.0.1:8000/docs`. Using the real LLM, create a workflow, answer `yes`, and check that it shows as `completed` in `GET /workflows`. Stop Postgres and start uvicorn again: startup should fail with the connection error. Start Postgres again afterwards.
- [ ] **Step 6:** Update `CLAUDE.md` as listed under Files.
- [ ] **Step 7: Commit:** `feat: list workflows over the API; phase 3 done`
