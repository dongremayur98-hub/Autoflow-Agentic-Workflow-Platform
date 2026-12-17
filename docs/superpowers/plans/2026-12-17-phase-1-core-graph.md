# Phase 1: Core Graph in the CLI — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A CLI that takes a business request, has the LLM plan it as steps, pauses for human approval (approve / reject / revise with feedback), then executes the steps one by one with the LLM.

**Architecture:** One LangGraph `StateGraph` over a Pydantic `WorkflowState`: `plan → approve → execute (loops once per step) → END`. `approve` pauses with `interrupt()`; the caller resumes with `Command(resume=answer)`. The checkpointer is `InMemorySaver` for now (Postgres in phase 2). No tools yet (phase 4); execution is LLM-only.

**Tech Stack:** Python 3.12, langchain 1.7 (`init_chat_model`), langgraph 1.3 (`StateGraph`, `interrupt`, `Command`, `InMemorySaver`), pydantic 2, pytest.

**Spec:** `CLAUDE.md` (Phases: "1 core graph in the CLI (plan → approve → execute)") and the course pattern in `01_email_agent/agent.py` of langgraph_course_2026 (interrupt in a review node, `Command(resume=...)`, `with_structured_output`).

## Global Constraints

- LLM is created only as `init_chat_model(os.environ["LLM_MODEL"])` from `langchain.chat_models`; never a provider class.
- Settings come from `.env` via `load_dotenv()`; `.env.example` stays in sync.
- Importing any module must not prompt for input, seed data or touch the network.
- The graph is built once in `autoflow/graph.py`; `main.py` imports it.
- Every workflow run uses its own `thread_id` (`uuid4().hex`); never hard-coded.
- Nodes are plain functions `(state: WorkflowState) -> dict` returning partial updates; wiring uses `add_node` / `add_edge` / `add_conditional_edges`.
- Minimal comments: only a one-line non-obvious *why*.

## Review Focus

1. **Approval answer with odd casing/whitespace** (`" Yes "`, `"Y"`): it approves. Tested in Task 2.
2. **Planner returns zero steps and the user approves:** the graph ends cleanly with `results == []` and doesn't hit an index error. Tested in Task 2.
3. **Two workflows interleaved on different `thread_id`s:** each keeps its own plan and results. Tested in Task 2.
4. **Revise feedback reaches the planner:** the second plan prompt contains the user's feedback text and the previous plan. Tested in Task 2.
5. **Empty answer at the CLI prompt:** re-prompts and doesn't treat it as revise/reject. Handled in `main.py` (Task 3), manual check.

---

### Task 1: Config, state and prompts

**Files:**
- Create: `autoflow/__init__.py` (empty), `autoflow/config.py`, `autoflow/state.py`, `autoflow/prompts.py`
- Create: `tests/conftest.py`
- Modify: `pyproject.toml` (via `uv add --dev pytest`)

**Interfaces:**
- Produces:
  - `autoflow.config.llm`: the chat model, `init_chat_model(os.environ["LLM_MODEL"])`, after `load_dotenv()`.
  - `autoflow.state.Plan(BaseModel)`: `steps: list[str]` (with `Field(description=...)` so the LLM knows each item is one concrete, ordered action).
  - `autoflow.state.WorkflowState(BaseModel)`: `request: str`; `plan: list[str] = []`; `decision: str = ""` (one of `"approve" | "reject" | "revise"`); `feedback: str = ""`; `results: list[str] = []`.
  - `autoflow.prompts.PLANNER_PROMPT`: format keys `{request}`, `{revision}`. `REVISION_PROMPT`: keys `{plan}`, `{feedback}` (filled into `{revision}` only when feedback exists). `EXECUTOR_PROMPT`: keys `{request}`, `{step}`, `{previous}`.

- [ ] **Step 1:** `uv add --dev pytest`
- [ ] **Step 2:** Write `tests/conftest.py`: `os.environ.setdefault("LLM_MODEL", "groq:openai/gpt-oss-20b")` and `os.environ.setdefault("GROQ_API_KEY", "test-key")`, so tests import cleanly without a real `.env`.
- [ ] **Step 3:** Write the four `autoflow/` files to the interfaces above.
- [ ] **Step 4:** Verify. Run `uv run python -c "import autoflow.config, autoflow.state, autoflow.prompts"` and expect no output and no error. Run `uv run pyright autoflow` and expect 0 errors.
- [ ] **Step 5:** Commit: `git add pyproject.toml uv.lock autoflow tests && git commit -m "feat: add config, state and prompts"`

### Task 2: Nodes and graph

**Files:**
- Create: `autoflow/nodes.py`, `autoflow/graph.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `llm`, `Plan`, `WorkflowState`, and the three prompts from Task 1.
- Produces:
  - `nodes.plan_node(state) -> dict`: `llm.with_structured_output(Plan).invoke(prompt)`; returns `{"plan": plan.steps, "results": [], "decision": "", "feedback": ""}`. `assert isinstance(plan, Plan)` keeps pyright happy.
  - `nodes.approve_node(state) -> dict`: `answer = interrupt({"request": ..., "plan": state.plan})`. Normalize with `.strip().lower()`. `"yes"`/`"y"` → `{"decision": "approve"}`. `"no"`/`"n"` → `{"decision": "reject"}`. Anything else → `{"decision": "revise", "feedback": answer.strip()}`. Nothing before `interrupt()` may have side effects, because the node re-runs from the top on resume.
  - `nodes.execute_node(state) -> dict`: runs `state.plan[len(state.results)]` via `llm.invoke(EXECUTOR_PROMPT...)`; returns `{"results": state.results + [response.text]}`.
  - `nodes.route_after_approval(state) -> str`: `"plan"` if revise, `END` if reject, else `route_after_execute(state)`.
  - `nodes.route_after_execute(state) -> str`: `"execute"` if `len(state.results) < len(state.plan)` else `END`.
  - `graph.graph`: compiled with `checkpointer=InMemorySaver()`. Edges: `START→plan→approve`; conditional `approve` → `{plan, execute, END}`; conditional `execute` → `{execute, END}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_graph.py`. A `FakeLLM` stands in for the model: `with_structured_output(schema)` returns an object whose `invoke(prompt)` records the prompt and returns `Plan(steps=self.steps)`; `invoke(prompt)` records it and returns `AIMessage(content=f"did: {n}")`. A fixture monkeypatches `autoflow.nodes.llm`. Helper `start(request) -> (config, result)` uses `{"configurable": {"thread_id": uuid4().hex}}`.

```python
def test_pauses_with_plan(fake):           # fake.steps = ["a", "b"]
    _, result = start("do x")
    assert result["__interrupt__"][0].value["plan"] == ["a", "b"]

def test_approve_runs_every_step(fake):
    config, _ = start("do x")
    result = graph.invoke(Command(resume=" Yes "), config)
    assert len(result["results"]) == 2 and "__interrupt__" not in result

def test_reject_ends_without_executing(fake):
    config, _ = start("do x")
    result = graph.invoke(Command(resume="no"), config)
    assert result["results"] == [] and result["decision"] == "reject"

def test_revise_replans_with_feedback(fake):
    config, _ = start("do x")
    result = graph.invoke(Command(resume="add a review step"), config)
    assert "__interrupt__" in result
    assert "add a review step" in fake.plan_prompts[-1] and "a" in fake.plan_prompts[-1]

def test_empty_plan_approved_ends(fake):   # fake.steps = []
    config, _ = start("do x")
    assert graph.invoke(Command(resume="y"), config)["results"] == []

def test_threads_are_independent(fake):
    c1, _ = start("one"); c2, _ = start("two")
    graph.invoke(Command(resume="no"), c2)
    assert len(graph.invoke(Command(resume="yes"), c1)["results"]) == 2
```

- [ ] **Step 2:** Run `uv run pytest -v`. Expect: FAIL, `ModuleNotFoundError: autoflow.nodes`.
- [ ] **Step 3:** Implement `autoflow/nodes.py`, then `autoflow/graph.py`, to the interfaces above.
- [ ] **Step 4:** Run `uv run pytest -v` and `uv run pyright`. Expect: 6 passed, 0 errors.
- [ ] **Step 5:** Commit: `git add autoflow tests && git commit -m "feat: plan, approve and execute graph"`

### Task 3: CLI entry point and docs

**Files:**
- Create: `main.py`
- Modify: `CLAUDE.md` (Dependencies: dev adds pytest; Phases: mark 1 ✅; Layout: note `autoflow/__init__.py`, `tests/conftest.py`)

**Interfaces:**
- Consumes: `autoflow.graph.graph`, `langgraph.types.Command`.
- Produces: `main()` behind `if __name__ == "__main__":`.

- [ ] **Step 1:** Write `main.py`:
  - `main()` reads the request with `input()` and makes `thread_id = uuid4().hex`.
  - It invokes `graph.invoke({"request": request}, config)`.
  - While `"__interrupt__"` is in the result, it prints the numbered plan and asks `Approve? (yes / no / or type changes)`. An empty answer re-prompts. It resumes with `Command(resume=answer)`.
  - At the end it prints each step with its result, or "Workflow rejected."
- [ ] **Step 2:** Manual run against real Groq: `uv run python main.py` with request "Draft an onboarding checklist for a new sales hire". Revise once ("make it 3 steps"), then answer `yes`. Expect a fresh plan after the revision, then 3 printed results. Also check that an empty answer re-prompts.
- [ ] **Step 3:** Update `CLAUDE.md` as listed above.
- [ ] **Step 4:** Commit: `git add main.py CLAUDE.md && git commit -m "feat: CLI for phase 1 workflow"`

**Out of scope (later phases):** Postgres persistence (2), API (3), tools (4), LLM error retries (5), logging (6). An LLM/network failure in Phase 1 crashes the CLI with the traceback; that's acceptable until phase 5.
