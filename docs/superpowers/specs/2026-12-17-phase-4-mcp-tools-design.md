# Phase 4: MCP tools — Design

## Intent

Autoflow is a resume project. Interviewers will look at it for a few minutes: the README, a demo run and maybe one file. This phase has to show real agent engineering, not a toy where "the LLM saves a note".

The demo story: **"Read acme.com and save a one-page brief to our notes."**
- The workflow plans the request, and you approve the plan.
- During execution, the LLM calls tools from two MCP servers: one we wrote (notes) and one we didn't (the official fetch server).
- Before any tool call that changes something (saving or deleting a note), the graph pauses and asks you, reusing the `interrupt` pattern from plan approval.

The talking points this phase must make true:
1. **MCP as plug-in tools:** servers are listed in a config file, so adding a server needs no code change.
2. **Two levels of human-in-the-loop:** you approve the plan, and you approve each side-effecting tool call.
3. **Safe by default:** the tool decides whether approval is needed, through the MCP standard's `readOnlyHint` annotation. A tool that doesn't declare itself read-only always asks.
4. **Async end to end:** the checkpointer, database, graph, API and MCP sessions are all async, the way production LangGraph services are built.
5. **The agent loop is visible:** it appears as graph nodes wired by hand, not hidden inside a prebuilt agent.

## Goals

- A notes MCP server (`mcp_servers/notes_server.py`) with notes stored in Postgres.
- The official fetch server (`uvx mcp-server-fetch`) connected through config.
- Each plan step runs as a tool-calling loop. The step's result is the LLM's final text answer.
- Tool calls that aren't read-only pause for approval, in both the CLI and the API.
- The whole stack is async. The CLI and the API keep every behavior they have today.

## Non-goals

- Retrying failed steps, or resuming `stopped` workflows. That's phase 5.
- Multiple uvicorn workers, auth, CORS and rate limiting.
- A web UI.
- Prompt or tool-selection tuning beyond what makes the demo run reliably.

## Anti-goals (failure even if it "works")

- A side-effecting tool runs without approval. That includes a tool that has no annotations at all.
- Importing a module starts an MCP server, opens a connection, or creates a table.
- A tool error or a fetch failure crashes the workflow. The LLM should see the error as the tool's result and carry on.
- Making the code harder to read for the sake of cleverness. Flat files and plain functions as nodes are still the rule (CLAUDE.md).

## Constraints

- All existing CLAUDE.md conventions still hold: `init_chat_model(os.environ["LLM_MODEL"])`, structured output with `method="json_schema"`, the graph built once in `graph.py`, `thread_id` = workflow id, and status derived from the checkpoint, never stored.
- **Library versions** (my call, made after the review):
  - `langchain-mcp-adapters` 0.3.2, the latest release, requires `mcp>=1.24,<2`, so the project pins `mcp` 1.x. I checked this on PyPI on 2026-12-17.
  - The notes server therefore uses the 1.x API: `FastMCP` from `mcp.server.fastmcp`, with annotations written as `ToolAnnotations(readOnlyHint=..., destructiveHint=...)` from `mcp.types`.
  - The client is `MultiServerMCPClient`. Its tools are coroutine-only and carry the MCP annotations in `tool.metadata`.
- **Fetch server:**
  - `mcp-server-fetch` needs `mcp>=2.3`, but it runs in its own `uvx` environment, so there's no conflict. MCP clients and servers agree on a protocol version when they connect.
  - The first task proves this with a real stdio round trip to both servers. If it fails, stop and come back to the user before building anything on top of it.
  - The fetch tool declares itself read-only, so it runs without approval.
- **Tests:**
  - They never call a real LLM.
  - Async tests use anyio's pytest plugin, which ships with `anyio` (already installed).
  - The async pool and the code under test must share one event loop. So API tests use `httpx.AsyncClient(transport=ASGITransport(app))` inside an anyio test, not `TestClient`, which runs the app on its own loop.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| 1 | Make the whole project async: `AsyncPostgresSaver`, async SQLAlchemy, `ainvoke`, `async def` endpoints, and `asyncio.run(main())` in the CLI | The biggest change: it touches db, graph, api, main and the tests. It's how production services are built and easy to defend in an interview. | **Chosen** |
| 2 | Stay synchronous and call `asyncio.run(tool.ainvoke(...))` inside the tools node | The least work, but it creates a new event loop for every tool call, and that's hard to defend if an interviewer asks why | Rejected |
| — | Use the prebuilt `create_agent` or `ToolNode` for the tool loop | Less code, but the loop is hidden and per-call approval still needs a custom node | Rejected; the nodes are written by hand |

The user picked the demo story ("B+C": notes plus fetch, plus approval) and approach 1.

## Design

### MCP servers and the client

**Config:** `mcp_servers.json` at the repo root uses the same shape `MultiServerMCPClient` takes:

```json
{
  "notes": {"transport": "stdio", "command": "uv", "args": ["run", "python", "mcp_servers/notes_server.py"]},
  "fetch": {"transport": "stdio", "command": "uvx", "args": ["mcp-server-fetch"]}
}
```

**Notes server** (`mcp_servers/notes_server.py`):
- It's a `FastMCP` server run over stdio.
- It's an entry point of its own, so it creates its `notes` table in `if __name__ == "__main__"` before `mcp.run()`.
- It reads `DATABASE_URL` from `.env`.
- Its tools:

| Tool | Annotation | What it does |
|---|---|---|
| `search_notes(query: str)` | read-only | Matches title or body; an empty query lists recent notes |
| `read_note(note_id: int)` | read-only | Returns one note |
| `save_note(title: str, body: str)` | — | Creates a note and returns its id |
| `delete_note(note_id: int)` | `destructive_hint=True` | Deletes a note |

  The `notes` table has `id`, `title`, `body` and `created_at`. An unknown id raises the SDK's `ToolError`, which the LLM sees as an error result.

**Client** (`autoflow/mcp_client.py`):
- `connect_tools()` is called once by each entry point, next to `init_db()`. It opens long-lived MCP sessions for every configured server and loads their tools into a module-level `tools: list[BaseTool]`.
- `close_tools()` closes them.
- Long-lived sessions avoid starting a new subprocess for every tool call.
- Nothing connects at import.
- **If a configured server fails to start, it fails fast** (my call). `connect_tools()` raises an error that names the server, and the CLI prints one line saying which server failed, like it does when Postgres is down. A half-working tool set would make the demo misleading.
- **`main.py history` doesn't connect to the servers at all** (my call). Only `new`, `open` and the API do.

**Read-only check** (`autoflow/tools.py`): `is_read_only(tool: BaseTool) -> bool` reads the MCP read-only annotation from `tool.metadata`. If it's missing, the answer is `False`.

### Graph

```
START → plan → approve_plan ─┬─ revise → plan
                             ├─ reject → END
                             └─ approve → execute ⇄ (approve_tools) ⇄ tools
                                              └─ step done → execute (next step) or END
```

**State** gets two new fields:
- `messages: Annotated[list[AnyMessage], add_messages]` holds the current step's tool conversation. It's cleared when the step finishes.
- `tool_rounds: int` counts LLM tool rounds in the current step. It resets when the step finishes.

**Nodes:**
- **`execute`:** calls the LLM with tools bound (`llm.bind_tools(tools)`). The prompt names the step, the request and earlier results.
  - If the reply has no tool calls, that text is the step's result: it's appended to `results`, and `messages` and `tool_rounds` reset.
  - Otherwise the reply goes into `messages`, and `tool_rounds` goes up by 1.
  - **Cap** (my call): once a step reaches `MAX_TOOL_ROUNDS = 6`, `execute` calls the LLM *without* tools, with an instruction to give its result from what it has. So a step always ends with an answer instead of looping.
  - Callers pass `recursion_limit=100` in the run config. Even a 5-step plan at the cap stays well under that, so LangGraph's default limit of 25 can't stop a normal run.
- **`approve_tools`:** calls `interrupt({"kind": "tool", "tool_calls": [{"name", "args"}...]})`. The list holds **only the calls that need approval** (my call), because read-only calls never ask.
  - `yes`/`y` lets every call in the reply run.
  - Any other answer denies only the side-effecting calls: each gets a `ToolMessage` saying "Denied by the user: <answer>". The read-only calls in the same reply still run.
  - Either way, `tools` runs next and skips the calls that already have a denial message. The LLM sees the denial and continues the step without that action.
  - `approve_plan` (renamed from `approve`) now sends `{"kind": "plan", ...}`.
- **`plan`** (my call): the planner prompt lists the available tools, by name and description, so plan steps match what the tools can actually do. Plan tests give it fake tools.
- **`tools`:** a plain async function. It looks up each tool call by name, awaits `tool.ainvoke(call)`, and returns the `ToolMessage`s. An unknown tool name becomes an error `ToolMessage`, not an exception.

**Routing after `execute`:**
- The reply has tool calls and any of them isn't read-only → `approve_tools`, then `tools`.
- It has tool calls and all of them are read-only → `tools`.
- It has no tool calls: the next step → `execute`, or `END` after the last step.
- After `tools` → `execute`.

**Status:** `workflow_status` is unchanged, so both kinds of pause read as "awaiting approval". The interrupt value carries `kind`, which tells the CLI and the API what to show.

### Async conversion

- **`db.py`:**
  - `AsyncConnectionPool(open=False)` with the same three kwargs.
  - `AsyncPostgresSaver(pool)`.
  - `create_async_engine` with `postgresql+psycopg://`.
  - `async init_db()` keeps the fail-fast plain connection attempt first.
  - `add_workflow` and `list_workflows` become async.
- **`graph.py`:** nodes become `async def` where they await. Callers use `ainvoke` and `aget_state`.
- **`api.py`:**
  - `async def` endpoints. The lifespan runs `init_db()` and `connect_tools()`, and closes both.
  - The `running` set stays. Its lock becomes an `asyncio.Lock`, because the status check now awaits between "check" and "mark running".
  - `WorkflowOut` gains `pending: dict | None`, the interrupt value, so a UI knows whether it's approving a plan or tool calls.
- **`main.py`:** `asyncio.run(main())`. It keeps the same commands and messages. It shows tool calls (name and arguments) when a tool approval is pending. Calling `input()` directly is acceptable in a single-user CLI.

### Where things go
- **New:** `mcp_servers/notes_server.py`, `autoflow/mcp_client.py`, `autoflow/tools.py`, `mcp_servers.json`, `tests/test_notes_server.py`, `tests/test_tools.py`.
- **Changed:** `state.py`, `prompts.py`, `nodes.py`, `graph.py`, `db.py`, `api.py`, `main.py`, the existing tests and `CLAUDE.md`.
- **New dependencies:** `mcp`, `langchain-mcp-adapters`.
- **New dev dependency:** `httpx`, only if it isn't already installed transitively.

## Left to the builder

- The exact executor prompt wording. It should tell the model to use tools when they help and to reply with the step's result when done.
- How `FakeLLM` grows `bind_tools` and scripted tool calls for tests.
- Whether the notes server's own tests call its functions directly or go through an in-memory MCP client session. Either way, at least one test must exercise a real stdio round trip through `MultiServerMCPClient`.
- The exact metadata key path for the read-only hint. Verify it against the installed adapter version.
