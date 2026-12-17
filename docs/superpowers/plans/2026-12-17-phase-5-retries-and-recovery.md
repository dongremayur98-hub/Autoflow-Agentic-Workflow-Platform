# Phase 5: Retries and Recovery — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A transient LLM failure is retried automatically, and a workflow that still stops can be resumed from its last checkpoint, from both the CLI and the API.

**Architecture:**
- Retries: LangGraph's `RetryPolicy` on the `plan` and `execute` nodes, with a custom `retry_on` predicate. A failed attempt writes nothing to state, so a retry is always safe. Tool calls are not retried: `tools_node` already turns failures into messages for the LLM.
- Recovery: no new storage. The Postgres checkpoint already holds the state before the failed node, and `workflow_status` already reports it as `stopped` (this also covers a process that died mid-run). Resuming is `graph.ainvoke(None, config)`, which continues from that checkpoint. Only the entry points are new: `main.py open <id>` and `POST /workflows/{id}/resume`.
- Layering note: the Groq client already retries 429/5xx twice on its own (`ChatGroq.max_retries` defaults to 2). The node-level policy is a second, longer layer. It stays small (3 attempts, 1s initial backoff).

**Tech Stack:** LangGraph 1.3 (`RetryPolicy`), FastAPI, pytest with anyio, the existing Postgres setup.

**Spec:** `CLAUDE.md` ("5 retries and recovery", conventions) and the scope chosen in conversation: retry transient LLM failures, resume stopped workflows in CLI and API. Out of scope: tool retries, workflow timeouts, background workers, `error_handler` fallbacks.

## Global Constraints

- The graph is built once in `autoflow/graph.py`; entry points import it.
- Async everywhere; no blocking I/O from async code.
- No side effects at import.
- Every workflow uses its own `thread_id`; never hard-code one.
- Tests never call a real LLM; they use the `fake` fixture. Tests that run the API use `httpx.AsyncClient(transport=ASGITransport(app=app))`.
- Provider-agnostic: never import `groq` (or any provider SDK) in `autoflow/`. `LLM_MODEL` can name any provider.
- Comments: one-line non-obvious *why* only.
- Update CLAUDE.md in the same step as each change (conventions, commands, tests, phase status).
- Existing tests keep passing without edits, except where a task says otherwise.

## Review Focus

1. **Client errors (400/401/403/404 style)** → not retried; the workflow stops after one attempt. Tested in Task 1.
2. **Retries exhausted** → the error surfaces as before (`stopped`, not a crash) and the workflow stays resumable. Tested in Tasks 1 and 3.
3. **Resume after a failure mid-run** → finished steps are not redone, and tool calls already run are not run twice. Tested in Task 2.
4. **Resume on a workflow that is not stopped** (unknown, awaiting approval, completed, rejected, running) → 404 or 409, and the graph is not touched. Tested in Task 3.
5. **Resume that fails again** → 200 with status `stopped` and `error` set, still resumable. Tested in Task 3.

---

### Task 1: Retry policy on the LLM nodes

**Files:**
- Modify: `autoflow/nodes.py` (add `is_transient`)
- Modify: `autoflow/graph.py` (attach the policy to `plan` and `execute`)
- Modify: `tests/conftest.py` (FakeLLM can fail a scripted number of times)
- Test: `tests/test_graph.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Produces in `autoflow/nodes.py`: `is_transient(exc: Exception) -> bool`.
  - If `exc` has an integer `status_code`: `True` for 408, 409, 429 and any code >= 500; `False` otherwise.
  - Without a `status_code`: `default_retry_on(exc)` from `langgraph.types`. Connection and timeout errors from provider SDKs land here and are retried; `RuntimeError` and `ValueError` are not.
  - Reading `status_code` with `getattr` keeps it working for any provider.
- Produces in `autoflow/graph.py`: `llm_retry = RetryPolicy(max_attempts=3, initial_interval=1.0, retry_on=is_transient)`, passed as `retry_policy=llm_retry` to `add_node` for `plan` and `execute` only.
- Produces in `tests/conftest.py`:
  - `FakeLLM.failures: list[BaseException]`: each call to the planner or to `FakeLLM.ainvoke` first pops and raises the next one while the list is non-empty.
  - `FakeLLM.attempts: int`: counts every such call, failed or not.
  - The existing `fail_on_step` keeps working.

- [ ] **Step 1: Add the fake's failure script** in `tests/conftest.py` as described under Produces. Run `uv run pytest -q`; expected: all existing tests still pass.

- [ ] **Step 2: Write failing tests** in `tests/test_graph.py`. Define a test helper `class HttpError(Exception)` whose `__init__(self, status_code: int)` stores `self.status_code`. Use the file's existing `graph` fixture and `config_for`.

```python
@pytest.mark.parametrize("code, expected", [(408, True), (429, True), (500, True), (503, True), (400, False), (401, False), (404, False)])
def test_is_transient_by_status_code(code, expected):
    assert is_transient(HttpError(code)) is expected

def test_is_transient_without_status_code():
    assert is_transient(Exception("network down")) is True
    assert is_transient(RuntimeError("bug")) is False
```

```python
async def test_planner_retries_a_rate_limit(fake, graph):
    fake.failures = [HttpError(429)]
    await graph.ainvoke(WorkflowState(request="x"), config)
    assert workflow_status(await graph.aget_state(config)) == "awaiting approval"
    assert fake.attempts == 2

async def test_execute_retries_a_server_error(fake, graph):
    # plan first, then approve; fail only the first execute attempt
    ...
    fake.failures = [HttpError(503)]
    await graph.ainvoke(Command(resume="yes"), config)
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert len(snapshot.values["results"]) == 2
    assert fake.attempts == 4  # 1 planner call + 1 failed execute + 1 success per step

async def test_client_error_is_not_retried(fake, graph):
    fake.failures = [HttpError(401)]
    with pytest.raises(HttpError):
        await graph.ainvoke(WorkflowState(request="x"), config)
    assert fake.attempts == 1

async def test_exhausted_retries_leave_the_workflow_stopped(fake, graph):
    # plan and approve first
    fake.failures = [HttpError(503)] * 3
    with pytest.raises(HttpError):
        await graph.ainvoke(Command(resume="yes"), config)
    assert workflow_status(await graph.aget_state(config)) == "stopped"
    assert fake.attempts == 4  # 1 planner call + 3 failed execute attempts
```

- [ ] **Step 3: Run them to verify they fail.** `uv run pytest tests/test_graph.py -q -k "transient or retries or retried or not_retried"`. Expected: `ImportError` for `is_transient`.

- [ ] **Step 4: Implement `is_transient`** in `autoflow/nodes.py` as specified, and **attach `llm_retry`** in `autoflow/graph.py`.

- [ ] **Step 5: Run the full suite and pyright.** `uv run pytest -q && uv run pyright`. Expected: all pass, 0 errors. The retry tests take a few seconds because of real backoff; that is accepted.

- [ ] **Step 6: Update CLAUDE.md.** In "Graph", add a bullet: `plan` and `execute` retry transient LLM errors (`is_transient`: 408/409/429/5xx and errors without a status code, never 4xx) up to 3 attempts, 1s backoff; the Groq SDK retries underneath. In "Testing", add `FakeLLM.failures` and `attempts`.

- [ ] **Step 7: Commit.**

```bash
git add autoflow/nodes.py autoflow/graph.py tests/conftest.py tests/test_graph.py CLAUDE.md
git commit -m "feat: retry transient LLM errors on plan and execute"
```

---

### Task 2: Resume a stopped workflow from the CLI

**Files:**
- Modify: `main.py` (`drive`)
- Test: `tests/test_graph.py` (resume behavior), `tests/test_main.py` (CLI)
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: `workflow_status(snapshot)` and `config_for` from `autoflow/graph.py`; `FakeLLM.fail_on_step` from conftest (set it to `None` to "repair" the LLM).
- Produces: in `drive(workflow_id: str, request: str | None = None)`, when `request is None` and the status is `"stopped"`, call `await graph.ainvoke(None, config)` before the interrupt loop. The final line for a stopped workflow becomes `Workflow stopped. Resume with: uv run python main.py open <id>` (the existing tests look for the substring `Workflow stopped.`).

- [ ] **Step 1: Write graph-level tests** in `tests/test_graph.py`. These pin the LangGraph behavior the CLI and API rely on, so they are expected to pass right away; if one fails, stop and re-read the LangGraph resume docs before going on.

```python
async def test_resume_continues_from_the_failed_step(fake, graph):
    # plan, approve with fail_on_step = RuntimeError -> stopped
    fake.fail_on_step = None
    await graph.ainvoke(None, config)
    assert workflow_status(await graph.aget_state(config)) == "completed"
    assert len(snapshot.values["results"]) == 2

async def test_resume_does_not_redo_finished_steps(fake, graph):
    # let step 1 finish, then fail step 2 (script via fail_on_step set after the first step_prompts entry)
    # after resume: fake.step_prompts has exactly one prompt per step (2 total)

async def test_resume_does_not_rerun_a_tool_that_already_ran(fake, fake_tools, graph):
    # execute -> `save` tool call (approved) -> tools runs `save` -> next execute fails -> stopped
    # fail_on_step = None; ainvoke(None, config); fake_tools has exactly one ("save", ...) call
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_graph.py -q -k resume`. Expected: PASS.

- [ ] **Step 3: Write failing CLI tests** in `tests/test_main.py`, following the file's existing style for stubbing `ask`, `init_db`/`close_db` and `connect_tools`.
  - `test_open_stopped_workflow_resumes_and_prints_results`: stop a workflow with `fail_on_step = RuntimeError`, set it to `None`, run `main.run(["open", id])`; the output contains `## research the market` and `## write the memo`.
  - `test_stopped_workflow_prints_the_resume_command`: the existing mid-execution failure output now also contains `main.py open <id>`.
  - `test_open_completed_workflow_does_not_run_the_graph`: spy on `graph.ainvoke`; opening a completed workflow calls it zero times.

- [ ] **Step 4: Run them to verify they fail.** Expected: the resume tests fail (nothing resumes), the spy test passes.

- [ ] **Step 5: Implement the change in `drive`** as specified above.

- [ ] **Step 6: Run the full suite and pyright.** Expected: all pass, 0 errors.

- [ ] **Step 7: Update CLAUDE.md.** In "Commands", note that `main.py open <id>` also resumes a stopped workflow. In "Persistence", note that `stopped` covers both an exhausted retry and a crashed process, and `ainvoke(None, config)` resumes it.

- [ ] **Step 8: Commit.**

```bash
git add main.py tests/test_graph.py tests/test_main.py CLAUDE.md
git commit -m "feat: resume a stopped workflow from the CLI"
```

---

### Task 3: Resume endpoint in the API

**Files:**
- Modify: `autoflow/api.py`
- Test: `tests/test_api.py`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: the existing `running`, `running_lock`, `workflow_out`, `run`.
- Produces in `autoflow/api.py`:
  - `async def claim(workflow_id: str, wanted: str, interrupt_id: str | None = None) -> None`: under `running_lock`, reads `workflow_out`; raises `HTTPException(404, "Workflow not found")` if unknown; `HTTPException(409, f"Workflow is {status}, not {wanted}")` if the status differs from `wanted`; `HTTPException(409, "That approval is out of date; reload the workflow")` if `interrupt_id` is given and differs from the pending one; otherwise adds the id to `running`.
  - `answer_workflow` becomes `await claim(workflow_id, "awaiting approval", body.interrupt_id)` followed by `run(...)`. Its behavior and messages do not change.
  - `run` accepts `WorkflowState | Command | None`.
  - `POST /workflows/{workflow_id}/resume` → `WorkflowOut`: `await claim(workflow_id, "stopped")`, then `await run(workflow_id, None)`.

- [ ] **Step 1: Write failing tests** in `tests/test_api.py`, using the file's `client`, `wid` and `fake` fixtures.
  - `test_resume_after_execute_failure_completes`: create, answer "yes" with `fail_on_step = RuntimeError` (status `stopped`), set it to `None`, `POST /resume` → 200, `status == "completed"`, `len(results) == 2`.
  - `test_resume_after_planner_failure_returns_the_plan`: create with `fake.steps = None` (status `stopped`), set `fake.steps` to two steps, `POST /resume` → 200, `status == "awaiting approval"`, plan has two steps.
  - `test_resume_unknown_workflow_is_404`.
  - `test_resume_when_not_stopped_is_409`: one workflow awaiting approval and one completed; both → 409, and `fake.step_prompts` is unchanged.
  - `test_resume_while_running_is_409`: follow the pattern of `test_second_answer_while_running_is_409`.
  - `test_resume_that_fails_again_is_reported_and_stays_resumable`: leave `fail_on_step` set; `POST /resume` → 200, `status == "stopped"`, `error == "LLM unavailable"`; then clear it and resume again → `completed`.

- [ ] **Step 2: Run them to verify they fail.** `uv run pytest tests/test_api.py -q -k resume`. Expected: 404 or 405 on the missing route.

- [ ] **Step 3: Implement `claim`, refactor `answer_workflow`, add the endpoint** as specified. The existing answer tests, including stale `interrupt_id` and double answer, must pass unchanged.

- [ ] **Step 4: Run the full suite and pyright.** `uv run pytest -q && uv run pyright`. Expected: all pass, 0 errors.

- [ ] **Step 5: Manual check against real Postgres.** Start the API with a deliberately bad key: `GROQ_API_KEY=bad uv run uvicorn autoflow.api:app`. At `/docs`, `POST /workflows` should return at once (a 401 is not retried) with `status: "stopped"` and an `error`. Stop the server, restart it with the real key, `POST /workflows/{id}/resume`, and confirm it returns the plan. This also proves that a restarted process can resume.

- [ ] **Step 6: Update CLAUDE.md.** In "API", add `POST /workflows/{id}/resume` (404 unknown, 409 unless `stopped`; shares `claim()` with `/answer`). In "Phases", mark `5 retries and recovery ✅`. Update the "Built so far" line only if the layout changed (it should not).

- [ ] **Step 7: Commit.**

```bash
git add autoflow/api.py tests/test_api.py CLAUDE.md
git commit -m "feat: resume endpoint for stopped workflows; phase 5 done"
```

---

## Self-review notes

- **Coverage:** retries → Task 1; resume at the graph level → Task 2; CLI → Task 2; API → Task 3; docs in every task.
- **Names used across tasks:** `is_transient`, `llm_retry`, `FakeLLM.failures`, `FakeLLM.attempts`, `claim`, `HttpError` (test-only helper, defined in `tests/test_graph.py`). Task 3 reuses only the existing `fail_on_step`, not `failures`.
- **Left out on purpose:** an empty planner reply is not retried. The `json_schema` method already avoids it, and retrying would slow two existing tests with real backoff.
