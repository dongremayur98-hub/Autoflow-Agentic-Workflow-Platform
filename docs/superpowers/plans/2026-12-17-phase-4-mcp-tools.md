# Phase 4: MCP Tools — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Workflow steps call real tools from two MCP servers: our own notes server and the official fetch server. Any tool that doesn't declare itself read-only pauses for human approval, and the whole stack is async.

**Architecture:**
- First, the project goes async (db, graph, CLI, API) with no behavior change, so the existing tests prove the conversion.
- Then the notes server and the MCP client are added and tested against real stdio subprocesses.
- Then the graph's execute step becomes a hand-wired tool loop: `execute ⇄ approve_tools ⇄ tools`.
- Finally, the CLI and the API show tool approvals.

**Tech Stack:**
- `mcp` 1.x (`FastMCP`)
- `langchain-mcp-adapters` (`MultiServerMCPClient`)
- `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`)
- psycopg `AsyncConnectionPool`
- SQLAlchemy async engine
- FastAPI
- anyio's pytest plugin
- httpx (`AsyncClient` + `ASGITransport`)

**Spec:** `docs/superpowers/specs/2026-12-17-phase-4-mcp-tools-design.md`. The project conventions are in `CLAUDE.md`.

## Global Constraints

- The LLM is always `init_chat_model(os.environ["LLM_MODEL"])`, and structured output uses `method="json_schema"`.
- No side effects at import. Only entry points (`main.py`, the API lifespan, and the notes server's `__main__`) open connections, start MCP servers or create tables.
- The graph is compiled once in `autoflow/graph.py`, and `builder` stays exported for tests.
- `thread_id` = workflow id = `uuid4().hex`. Status is always derived from the checkpoint and never stored, except for the API's in-process `running` set.
- `mcp` is pinned to `>=1.24,<2`, because `langchain-mcp-adapters` 0.3.2 requires it. The notes server uses `FastMCP` from `mcp.server.fastmcp` and `ToolAnnotations(readOnlyHint=..., destructiveHint=...)`.
- A tool is read-only only if its MCP annotations say `readOnlyHint` is true. If the annotations are missing, it is not read-only.
- `MAX_TOOL_ROUNDS = 6` per step. Every graph run passes `recursion_limit=100`.
- Approval answers: `yes`/`y` approves. For a plan, `no`/`n` rejects and other text is feedback. For tools, any answer other than yes denies, and the reason is sent to the LLM.
- Tests never call a real LLM. Async tests use `@pytest.mark.anyio` with a session-scoped `anyio_backend` fixture returning `"asyncio"`. That keeps one event loop for the session-scoped async pool. API tests use `httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test")`.
- The code style is flat files and plain functions as nodes, with edges wired by hand and comments only for a non-obvious why.

## Review Focus

1. **A tool with no annotations at all** must still need approval. Tested in Task 2 (`is_read_only`) and Task 3 (the graph pauses).
2. **A tool call that raises,** for example because the fetch server crashed or there's no network, becomes an error `ToolMessage`. The step continues and the workflow doesn't stop. Tested in Task 3.
3. **The LLM asks for a tool name that doesn't exist:** that becomes an error `ToolMessage`, not a crash. Tested in Task 3.
4. **A deny answer for a mixed batch of tool calls** denies only the calls that need approval, and the read-only ones still run. Tested in Task 3.
5. **A configured MCP server that can't start,** for example a missing binary, fails at startup with an error naming the server, and the CLI prints one line. Tested in Task 2 (the error) and Task 4 (the CLI message).

---

### Task 1: Async conversion, with no behavior change

**Files:**
- Modify: `autoflow/db.py`, `autoflow/nodes.py`, `autoflow/graph.py`, `autoflow/api.py`, `main.py`
- Modify: `tests/conftest.py`, `tests/test_graph.py`, `tests/test_db.py`, `tests/test_main.py`, `tests/test_api.py`
- Modify: `pyproject.toml`. Run `uv add --dev httpx` only if `import httpx` fails in `.venv`; it is currently installed transitively.

**Interfaces:**
- Produces in `autoflow/db.py`:
  - `engine`: `create_async_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))`.
  - `pool: AsyncConnectionPool[AsyncConnection[DictRow]]`, with `open=False` and the same three kwargs as today.
  - `checkpointer = AsyncPostgresSaver(pool)`.
  - `async def init_db() -> None`:
    - First, one plain `await psycopg.AsyncConnection.connect(DATABASE_URL, connect_timeout=5)`, closed straight away.
    - Then `await pool.open(wait=True, timeout=5)` and `await checkpointer.setup()`.
    - Then `create_all` through `conn.run_sync`.
    - It must be safe to call twice, including after the pool is already open: skip `pool.open` if `not pool.closed`.
  - `async def close_db() -> None`: `await pool.close()`, then `await engine.dispose()`.
  - `async def add_workflow(workflow_id: str, request: str) -> None`.
  - `async def list_workflows(limit: int = 20) -> list[Workflow]`: uses `AsyncSession(engine, expire_on_commit=False)`.
- Produces in `autoflow/graph.py`: `config_for(workflow_id: str) -> RunnableConfig` now returns `{"configurable": {"thread_id": workflow_id}, "recursion_limit": 100}`. `workflow_status` is unchanged.
- Produces in `autoflow/nodes.py`: `plan_node` and `execute_node` become `async def` and use `ainvoke`.
- Produces in `main.py`:
  - `async def drive(...)`, `async def new()`, `async def history()`, `async def open_workflow(...)`.
  - `async def run(args: list[str]) -> int` holds today's `main()` body and ends with `await close_db()` in `finally`.
  - `def main() -> int: return asyncio.run(run(sys.argv[1:]))`.
- Produces in `autoflow/api.py`:
  - `async def` endpoints.
  - The lifespan awaits `init_db()`, then `close_db()` on shutdown.
  - `running_lock = asyncio.Lock()`.
- Test fixtures in `tests/conftest.py`:
  - `anyio_backend` (session scope, `"asyncio"`).
  - An async session-scoped `database`: `await init_db()`, `yield`, `await close_db()`.
  - `FakePlanner.ainvoke` and `FakeLLM.ainvoke` replace the sync `invoke`, with the same recording and `fail_on_step` behavior.

- [ ] **Step 1:** Convert the tests first. Every test that drives the graph or the database becomes `async def` with `@pytest.mark.anyio`, and uses `ainvoke`, `aget_state` and `await` on the db helpers.
  - `test_api.py` switches to an `AsyncClient` fixture.
  - Its two race tests use an `asyncio.Event` instead of threads: the patched `fake.ainvoke` sets `started`, then awaits `release`, and the first request runs as `asyncio.create_task(...)`.
  - `test_db.py`'s restart test builds its second saver as `AsyncPostgresSaver(pool)`.
- [ ] **Step 2:** Run `uv run pytest -q`. Expected: failures or errors from calling sync APIs with `await`, or the reverse. No assertion about behavior should be the cause.
- [ ] **Step 3:** Convert `db.py`, `nodes.py`, `graph.py`, `api.py` and `main.py` as specified in the interfaces above.
- [ ] **Step 4:** Run `uv run pytest -q`, then `uv run pyright`. Expected: **35 passed** (the same count as before), and 0 errors.
- [ ] **Step 5:** Smoke test.
  - Run `uv run python main.py history`: it lists workflows as before.
  - Then, with the real LLM, run `printf 'Write a haiku about bread\nn\n' | uv run python main.py`: it plans, then prints `Workflow rejected.`
- [ ] **Step 6:** Commit `refactor: make db, graph, CLI and API async`.

### Task 2: Notes MCP server and MCP client

**Files:**
- Modify: `pyproject.toml` (`uv add "mcp>=1.24,<2" langchain-mcp-adapters`)
- Create: `mcp_servers/notes_server.py`, `mcp_servers.json`, `autoflow/mcp_client.py`, `autoflow/tools.py`
- Test: `tests/test_notes_server.py`, `tests/test_tools.py`

**Interfaces:**
- Produces in `mcp_servers/notes_server.py`:
  - The server is self-contained. It must not import `autoflow`, because `autoflow.config` needs `LLM_MODEL`.
  - It calls `load_dotenv()` and reads `os.environ["DATABASE_URL"]`.
  - It uses a sync SQLAlchemy engine. That's acceptable because it runs in its own process with one client.
  - `class Note(Base)`, with table `notes`: `id: int` primary key, `title` and `body` as `Text`, `created_at` with `server_default=func.now()`.
  - `create_tables() -> None`.
  - `mcp = FastMCP("notes")`.
  - `__main__` runs `create_tables()`, then `mcp.run()`.
  - Tools, registered with `@mcp.tool(annotations=...)` and directly callable as plain functions:

    | Tool | Annotations | Returns |
    |---|---|---|
    | `search_notes(query: str = "")` | `readOnlyHint=True` | `list[dict]` of `{"id", "title", "snippet"}`: the newest 20, matched case-insensitively on title or body; the snippet is the first 200 characters of the body |
    | `read_note(note_id: int)` | `readOnlyHint=True` | `dict` of `{"id", "title", "body", "created_at"}`, with `created_at` as an ISO string |
    | `save_note(title: str, body: str)` | none | `{"id": int}` |
    | `delete_note(note_id: int)` | `destructiveHint=True` | `{"deleted": int}` |

    An unknown id raises `ToolError(f"No note with id {note_id}")`.
- `mcp_servers.json`:
  - `notes` is stdio: `"command": "uv"`, `"args": ["run", "python", "mcp_servers/notes_server.py"]`, `"env": {"DATABASE_URL": "${DATABASE_URL}"}`.
  - `fetch` is stdio: `"command": "uvx"`, `"args": ["mcp-server-fetch"]`.
  - Servers get only the env vars listed for them: the MCP SDK adds a safe default set such as PATH and HOME. So `GROQ_API_KEY` never reaches a third-party server, and tests pass the test database through.
- Produces in `autoflow/mcp_client.py`:
  - `CONFIG_PATH = Path(__file__).resolve().parent.parent / "mcp_servers.json"`.
  - `tools: list[BaseTool] = []`, which `connect_tools` fills in place.
  - `class ToolServerError(Exception)`, with the message `f"MCP server '{name}' failed to start: {cause}"`.
  - `load_connections(path: Path = CONFIG_PATH) -> dict[str, dict]`: parses the JSON and runs `os.path.expandvars` on every `env` value.
  - `async def connect_tools(path: Path = CONFIG_PATH) -> None`:
    - For each server, it enters `client.session(name)` on a module-level `AsyncExitStack` and extends `tools` with `await load_mcp_tools(session, ...)`.
    - Any failure while doing that closes what was opened and raises `ToolServerError` for that server.
  - `async def close_tools() -> None`: closes the stack and clears `tools`.
- Produces in `autoflow/tools.py`:
  - `is_read_only(tool: BaseTool) -> bool`.
  - `find_tool(name: str) -> BaseTool | None`: searches `autoflow.mcp_client.tools`. Read the module attribute at call time, so tests can monkeypatch it.
  - Step 1's round-trip test shows the exact metadata key the adapter uses for the read-only hint. Record it in the ledger as a ruling, because Task 3's fake tools must copy that shape.

- [ ] **Step 1: Write failing tests**
  - `tests/test_notes_server.py` calls the tool functions directly against `autoflow_test`. The fixture runs `create_tables()` and `TRUNCATE notes RESTART IDENTITY`.

```python
def test_save_then_read():
    note_id = save_note("Acme", "Met their CTO")["id"]
    assert read_note(note_id)["body"] == "Met their CTO"

def test_search_matches_title_or_body_case_insensitive():
    save_note("Acme", "pricing call"); save_note("Globex", "ACME competitor")
    assert {n["title"] for n in search_notes("acme")} == {"Acme", "Globex"}

def test_empty_search_lists_newest_first():
    save_note("first", "a"); save_note("second", "b")
    assert [n["title"] for n in search_notes()] == ["second", "first"]

def test_read_or_delete_unknown_id_raises_tool_error():
    with pytest.raises(ToolError, match="No note with id 999"): read_note(999)
    with pytest.raises(ToolError, match="No note with id 999"): delete_note(999)
```

  - `tests/test_tools.py` makes real stdio round trips (`@pytest.mark.anyio`). It writes a temporary config containing only `notes`, with `env` `{"DATABASE_URL": "${DATABASE_URL}"}`, and calls `close_tools()` in teardown.

```python
async def test_connect_loads_notes_tools_with_read_only_flags(notes_config):
    await connect_tools(notes_config)
    flags = {t.name: is_read_only(t) for t in mcp_client.tools}
    assert flags == {"search_notes": True, "read_note": True, "save_note": False, "delete_note": False}

async def test_saved_note_lands_in_the_test_database(notes_config):
    await connect_tools(notes_config)
    await find_tool("save_note").ainvoke({"title": "t", "body": "b"})
    # read back with a direct SQL query on the test engine: exactly one note titled "t"

def test_tool_without_annotations_is_not_read_only():
    assert is_read_only(StructuredTool.from_function(lambda: "x", name="bare", description="d")) is False

async def test_server_that_cannot_start_names_itself(tmp_path):
    # config: {"broken": {"transport": "stdio", "command": "definitely-not-a-command", "args": []}}
    with pytest.raises(ToolServerError, match="MCP server 'broken' failed to start"): await connect_tools(path)
```

- [ ] **Step 2:** Run `uv run pytest tests/test_notes_server.py tests/test_tools.py -q`. Expected: import errors, because the modules don't exist yet.
- [ ] **Step 3:** Add the dependencies and implement the four files as specified in the interfaces above.
- [ ] **Step 4:** Run `uv run pytest -q`, then `uv run pyright`. Expected: everything passes (35 + 8) and pyright reports 0 errors. Record the read-only metadata key as a ledger ruling.
- [ ] **Step 5: Check the fetch server.** Write a short script in the scratchpad that runs `connect_tools()` with the real `mcp_servers.json` and calls the `fetch` tool on `https://example.com`.
  - Expected: page text that contains "Example Domain", and `is_read_only(fetch) is True`.
  - **If either fails, stop and report to the user before going on.** That's the spec's check that a 1.x client works with the 2.x server.
- [ ] **Step 6:** Commit `feat: notes MCP server and config-driven MCP client`.

### Task 3: The tool loop in the graph

**Files:**
- Modify: `autoflow/state.py`, `autoflow/prompts.py`, `autoflow/nodes.py`, `autoflow/graph.py`
- Modify: `tests/conftest.py`: `FakeLLM` grows tools support.
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `is_read_only` and `find_tool` from Task 2, and `autoflow.mcp_client.tools`.
- Produces in `autoflow/state.py`: `WorkflowState` gains `messages: Annotated[list[AnyMessage], add_messages] = []` and `tool_rounds: int = 0`.
- Produces in `autoflow/prompts.py`:
  - `PLANNER_PROMPT` gets a `{tools}` slot, filled with `"- name: description"` lines, or `"None"` when there are no tools.
  - `EXECUTOR_PROMPT` tells the model to use tools when they help and to reply with the step's result when done.
  - `FINISH_PROMPT`: "You have used your tool budget for this step. Reply now with the step's result from what you have."
- Produces in `autoflow/nodes.py`:
  - `MAX_TOOL_ROUNDS = 6`.
  - `plan_node`: the prompt lists `mcp_client.tools`.
  - `approve_plan_node` (renamed from `approve_node`): `interrupt({"kind": "plan", "request": ..., "plan": ...})`.
  - `execute_node`:
    - If `messages` is empty, it starts with `HumanMessage(EXECUTOR_PROMPT...)`.
    - Below the cap, it calls `llm.bind_tools(mcp_client.tools).ainvoke(messages)`. At the cap, it calls `llm.ainvoke(messages + [HumanMessage(FINISH_PROMPT)])`.
    - If the reply has tool calls, it returns `{"messages": [<new prompt if any>, reply], "tool_rounds": +1}`.
    - Otherwise it returns `{"results": results + [reply.text], "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)], "tool_rounds": 0}`.
  - `approve_tools_node`:
    - `pending` is the calls in the last `AIMessage` for which `find_tool` returns `None` or `is_read_only` is `False`.
    - It calls `interrupt({"kind": "tool", "tool_calls": [{"name", "args"}...]})`.
    - Yes → `{}`. Anything else → `{"messages": [ToolMessage(f"Denied by the user: {answer}", tool_call_id=..., name=..., status="error") for each pending call]}`.
  - `tools_node`:
    - It runs every call in the last `AIMessage` that doesn't already have a `ToolMessage` after it.
    - It uses `await tool.ainvoke(call)`.
    - An unknown name becomes `ToolMessage("Unknown tool: <name>", status="error")`. Any `Exception` raised by a tool becomes `ToolMessage(f"Tool failed: {e}", status="error")`.
  - `route_after_plan_approval`: revise → `"plan"`, reject → `END`, approve → `"execute"`.
  - `route_after_execute`:
    - The last message is an `AIMessage` with tool calls, and any of them is pending → `"approve_tools"`.
    - The same, with every call read-only → `"tools"`.
    - Otherwise → `"execute"` if steps remain, else `END`.
- Produces in `autoflow/graph.py`, the wiring:
  - `START→plan→approve_plan`.
  - Conditional `approve_plan → [plan, execute, END]`.
  - Conditional `execute → [approve_tools, tools, execute, END]`.
  - `approve_tools→tools` and `tools→execute`.
- Produces in `tests/conftest.py`: `FakeLLM` gets the following.
  - `replies: list[AIMessage]`, a queue that `ainvoke` pops first. When it's empty, `ainvoke` keeps today's `AIMessage(content=f"result {n}")`.
  - `bind_tools(tools)` records `bound = [t.name for t in tools]` and returns an object whose `ainvoke` records `bound_calls += 1` and delegates.
  - `messages_seen: list[list]` holds the input to each call.
  - The fake tools are `lookup` (read-only), `save` (no annotations) and `boom` (read-only, raises `RuntimeError("connection lost")`). They are built with `StructuredTool.from_function` and `metadata` in the exact shape the Task 2 ruling recorded. A `fake_tools` fixture monkeypatches `autoflow.mcp_client.tools`.

- [ ] **Step 1: Write failing tests** in `tests/test_graph.py`, with InMemorySaver. `tc(name, args, id)` builds a tool call, and `approve(graph, cfg, answer)` resumes. Existing tests change `approve_node` to `approve_plan_node` and assert `kind == "plan"`.

```python
async def test_read_only_tool_runs_without_approval(fake, fake_tools, graph):
    fake.replies = [AIMessage("", tool_calls=[tc("lookup", {"q": "acme"}, "1")]), AIMessage("brief done")]
    # plan approved with "yes" → status completed; results[0] == "brief done"; lookup was called with q="acme"

async def test_write_tool_pauses_with_only_pending_calls(fake, fake_tools, graph):
    fake.replies = [AIMessage("", tool_calls=[tc("lookup", {"q": "a"}, "1"), tc("save", {"text": "x"}, "2")])]
    # after plan "yes": interrupt value == {"kind": "tool", "tool_calls": [{"name": "save", "args": {"text": "x"}}]}; save not yet called

async def test_approved_write_tool_runs(fake, fake_tools, graph): ...     # tool "yes" → save called once, workflow completes

async def test_denied_write_tool_tells_llm_and_read_only_still_runs(fake, fake_tools, graph):
    # mixed batch; tool answer "not now" → save never called, lookup called;
    # the next LLM input contains ToolMessage "Denied by the user: not now" with status "error"

async def test_unknown_tool_becomes_error_message(fake, fake_tools, graph):
    # reply calls "nope" → it counts as pending (asks for approval); after "yes", the LLM sees "Unknown tool: nope"; workflow completes

async def test_failing_tool_becomes_error_message(fake, fake_tools, graph):
    # reply calls "boom" → the LLM sees "Tool failed: connection lost"; status completed, not stopped

async def test_tool_round_cap_forces_final_answer(fake, fake_tools, graph):
    fake.replies = [AIMessage("", tool_calls=[tc("lookup", {"q": "a"}, str(i))]) for i in range(6)] + [AIMessage("final")]
    # results[0] == "final"; fake.bound_calls == 6 (the 7th call was unbound)

async def test_messages_reset_between_steps(fake, fake_tools, graph):
    # step 1 uses a tool; the first LLM input for step 2 has exactly one message (its own prompt)

async def test_long_tool_heavy_run_is_not_cut_off(fake, fake_tools, graph):
    # 4-step plan, 3 lookup rounds per step (more than LangGraph's default limit of 25) → completed

async def test_planner_prompt_lists_tools(fake, fake_tools, graph):
    # fake.plan_prompts[0] contains "- lookup:" and "- save:"
```

- [ ] **Step 2:** Run `uv run pytest tests/test_graph.py -q`. Expected: the new tests fail, with tool replies ignored, no `"tool"` interrupt and missing `kind`. Fixture import errors are not acceptable.
- [ ] **Step 3:** Implement state, prompts, nodes and graph as specified in the interfaces above.
- [ ] **Step 4:** Run `uv run pytest -q`, then `uv run pyright`. Expected: everything passes and pyright reports 0 errors.
- [ ] **Step 5:** Commit `feat: tool-calling loop with approval for side-effecting tools`.

### Task 4: CLI and API tool approval, the real demo, and docs

**Files:**
- Modify: `main.py`, `autoflow/api.py`, `CLAUDE.md`
- Test: `tests/test_main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `connect_tools`, `close_tools` and `ToolServerError` from Task 2, and the interrupt payloads with `kind` from Task 3.
- Produces in `autoflow/api.py`:
  - `WorkflowOut.pending: dict | None`: the first interrupt's value, or `None`.
  - The lifespan runs `init_db()`, then `connect_tools()`. On shutdown it runs `close_tools()`, then `close_db()`.
- Produces in `main.py`:
  - `drive` prints a pending plan as numbered steps, as today, followed by the prompt `Approve? (yes / no / or type changes)`.
  - It prints a pending tool approval as `The workflow wants to run:` followed by one `  name(args as JSON)` line per call, then the prompt `Allow? (yes / or say why not)`.
  - `run()` calls `connect_tools()` for `new` and `open`, never for `history`, and closes it in `finally`.
  - `ToolServerError` prints `Can't start an MCP server: <message>` and returns 1.

- [ ] **Step 1: Write failing tests.**
  - In `test_api.py`, using `fake_tools`:
    - `test_tool_approval_round_trip`: create a workflow, check `pending.kind == "plan"`, answer `yes`, then check status `"awaiting approval"` with `pending == {"kind": "tool", "tool_calls": [{"name": "save", "args": {...}}]}`. Answer `yes`, then check status `"completed"` and `pending is None`.
  - In `test_main.py`:
    - `test_tool_approval_is_shown_and_answered` prints `The workflow wants to run:` and `save({"text": "x"})`, and completes after `yes`.
    - `test_unstartable_mcp_server_prints_one_line` monkeypatches `connect_tools` to raise `ToolServerError("broken", ...)`. `run([])` should return 1 and print `Can't start an MCP server: MCP server 'broken' failed to start`, with no traceback.
- [ ] **Step 2:** Run `uv run pytest tests/test_api.py tests/test_main.py -q`. Expected: the new tests fail because `pending` is missing, the output is missing, and `ToolServerError` isn't caught.
- [ ] **Step 3:** Implement the changes listed in the interfaces above.
- [ ] **Step 4:** Run `uv run pytest -q`, then `uv run pyright`. Expected: everything passes and pyright reports 0 errors.
- [ ] **Step 5: Real demo** (real LLM, real servers).
  - Run `uv run python main.py` with the request "Read https://example.com and save a one-page brief to our notes."
  - Expected:
    - The plan mentions fetching and saving.
    - `fetch` runs without asking.
    - `save_note` asks `Allow?`, and after `yes` the workflow completes.
    - Then `uv run python main.py history` shows it as completed.
  - Repeat once through the API at `/docs` and answer `no` to the save: the LLM's step result should acknowledge that it didn't save.
- [ ] **Step 6:** Update `CLAUDE.md`:
  - Layout: built so far now includes mcp_client, tools, notes_server and `mcp_servers.json`.
  - Graph section: the phase 4 wiring, interrupt kinds, `MAX_TOOL_ROUNDS` and `recursion_limit`.
  - A new MCP section: config-driven servers, env passed only when listed, `readOnlyHint` approval rule, and why `mcp` is pinned to 1.x.
  - Persistence: everything is async (`AsyncPostgresSaver`, async engine, `close_db`).
  - Testing: anyio, the session `anyio_backend`, `AsyncClient` + `ASGITransport`, and `fake_tools`.
  - Dependencies: `mcp`, `langchain-mcp-adapters`.
  - Commands: the fetch server is started with `uvx`, which downloads it on first run.
  - Phases: mark phase 4 ✅.
- [ ] **Step 7:** Commit `feat: tool approvals in CLI and API; phase 4 done`.
