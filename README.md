# Autoflow

**An agentic workflow platform that plans a business request, waits for a human to approve the plan, and then carries it out with MCP tools, pausing again before any tool call that could change something.**

Autoflow is built on LangGraph, LangChain, the Model Context Protocol (MCP), FastAPI and PostgreSQL. It focuses on what happens when an agent's actions have side effects:

- who approves them
- what happens when a tool times out halfway through a write
- how a crashed workflow resumes without doing anything twice

> **Status:** a development project, not deployed. The core workflow, persistence, API, MCP tools, recovery and execution reliability are built and tested (206 tests). Authentication, a background worker and observability come next; see the [roadmap](#roadmap).

## Why

An LLM that can call tools can also take actions nobody intended. Three problems make this hard:

- **Untrusted input steers the model.** A fetched web page can carry instructions. A third-party MCP server describes its own tools, and nothing proves that description is true.
- **Side effects don't roll back.** If a tool call times out, the write may or may not have happened. A blind retry can send the email twice. Giving up can lose the work.
- **Long workflows get interrupted.** Processes crash, people take hours to approve, and the same approval gets clicked twice.

Autoflow's rule is that **the LLM proposes and deterministic code decides**. Plain code, not the model, decides whether a call needs approval, whether it has already run, whether it may be retried and when the workflow stops.

## How a workflow runs

1. **Plan.** The model turns the request into a list of steps, given the tools it can use. An empty plan, or one with more than 10 steps, fails before anyone is asked.
2. **Approve the plan.** The workflow pauses. A person answers `yes`, `no` or with feedback, which sends the plan back to be revised.
3. **Execute.** Each step runs as a tool-calling loop, with at most 6 tool rounds per step.
4. **Approve tool calls.** Read-only calls run straight away. Any call that might change something pauses for approval first. A denied call goes back to the model, with an instruction not to retry it.
5. **Reconcile when unsure.** If a write's outcome is unknown, the workflow pauses and asks a person: `retry`, `skip`, or `done <what happened>`.

Every pause is a LangGraph interrupt checkpointed in PostgreSQL. A workflow can wait for days, survive a restart and resume from the CLI or the API.

```mermaid
flowchart LR
  S(("start")) --> P["plan"]
  P --> AP{{"approve plan"}}
  AP -->|"feedback"| P
  AP -->|"no"| X(("end"))
  AP -->|"yes"| E["execute step<br/>LLM + MCP tools"]
  E -->|"read-only calls"| T["tools<br/>(through the ledger)"]
  E -->|"calls that may change something"| AT{{"approve tools"}}
  AT --> T
  T --> E
  T -->|"write outcome unknown"| R{{"reconcile"}}
  R --> T
  E -->|"all steps done"| X
```

<sub>Hexagons are human checkpoints: the graph pauses there until someone answers.</sub>

## Architecture

```mermaid
flowchart LR
  CLI["CLI<br/>main.py"] --> G
  API["FastAPI<br/>autoflow/api.py"] --> G
  G["LangGraph workflow<br/>autoflow/graph.py"] --> LLM["Chat model<br/>init_chat_model"]
  G --> MCP["MCP client<br/>langchain-mcp-adapters"]
  MCP --> N["notes server<br/>FastMCP, this repo"]
  MCP --> F["fetch server<br/>official, via uvx"]
  G --> L["Execution ledger<br/>autoflow/ledger.py"]
  G --> PG[("PostgreSQL<br/>checkpoints · workflows · tool_executions")]
  L --> PG
  N --> PG
```

- **One graph, two entry points.** The graph is built once in `autoflow/graph.py`. The CLI and the API both drive it through `run_graph`, so they behave the same way.
- **The checkpoint is the source of truth.** Workflow status (awaiting approval, needs reconciliation, stopped, failed, rejected, completed) is derived from the LangGraph checkpoint and never stored separately, so the two can't disagree.
- **Synchronous checkpoints.** The graph runs with `durability="sync"`, so a crash can't lose the last checkpoint. LangGraph's default writes checkpoints in the background.
- **Any chat model.** The model is created with LangChain's `init_chat_model` from a `provider:model` string. Groq's `openai/gpt-oss-20b` is the default, and switching provider is a one-line config change.

## Safety and reliability design

### Approvals fail closed

- A tool call runs without approval only if its MCP annotations say `readOnlyHint: true`. A tool with no annotations is treated as a write.
- When a tool batch is approved, only the calls that need approval are listed. Read-only calls in the same batch still run.
- An API answer must echo the `interrupt_id` it is answering. If a retried request, a second browser tab or a late click approves a pause that has since changed, it gets `409` and approves nothing.
- Checking the status and marking a workflow as running happen under one lock. A double-clicked answer gets `409` instead of running the plan twice.

### MCP tools are untrusted

The threat model:

- **Read-only does not mean harmless.** A prompt-injected web page could get the model to search your notes (read-only, so no approval) and then `fetch` a URL that carries the results out.
- **Annotations are claims, not guarantees.** A third-party server can mark a write tool as read-only.

What Autoflow does about it:

- **Per-server approval policy.** Setting `"approval": "always"` on a server in `mcp_servers.json` ignores its annotations and asks before every call.
- **Secrets scoped per server.** A server receives only the environment variables listed under its `env`, so the LLM API key never reaches a third-party server. A missing variable stops startup with an error.
- **Tool failures are data.** An unknown tool, an exception or a server-reported error becomes an error message to the model and never crashes the workflow.

### Every tool call goes through an execution ledger

Each call gets one row in `tool_executions` before it runs. The row is keyed by an idempotency key derived from the workflow, the model message and the call's position in it, never from the provider's call id. When a step runs again, for example after a crash, the ledger decides what to do with each call:

| The call's row | Read-only or idempotent tool | Other writes |
|---|---|---|
| New | run | run |
| Already succeeded or failed permanently | reuse the stored result, don't call again | reuse the stored result |
| Started but not finished, timed out, or failed transiently | run again with the same key | **ask a person** (reconcile) |

The ledger works with timeouts, retries and idempotent tools:

- **Timeouts and retries.** Each tool call has a timeout (30 s by default). Transient errors, such as timeouts, dropped connections and MCP connection errors, are retried with exponential backoff and jitter, at most 3 attempts. Only safe calls are retried. A write that times out is recorded as `outcome_unknown` and is never retried silently.
- **Idempotent tools.** A tool can declare an optional `idempotency_key` argument. Autoflow then hides that argument from the model, passes in the ledger key and treats the tool as safe to retry. The notes server's `save_note` works this way: a repeated key returns the earlier note instead of saving a second one.
- **Model calls.** Planning and execution retry transient model errors: 408, 409, 429, 5xx and malformed tool-call output. A permanent error such as a rejected API key ends the workflow as `failed`. An exhausted transient error leaves it `stopped` and resumable.

## Getting started

### Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and every dependency; `uvx` comes with it and runs the fetch server
- PostgreSQL 16 running locally
- An API key for the chat model; the default needs a [Groq](https://console.groq.com/) key

### Setup

```bash
uv sync                          # create .venv with the locked dependencies
cp .env.example .env             # then set GROQ_API_KEY (and LLM_MODEL to switch provider)
createdb autoflow                # the app database
createdb autoflow_test           # the test database
uv run alembic upgrade head      # create or update the schema
```

The app checks the schema at startup. If the database is behind, it stops and tells you to run `alembic upgrade head`.

### CLI

```bash
uv run python main.py              # start a new workflow: describe it, then answer each pause
uv run python main.py history      # list workflows with their status
uv run python main.py open <id>    # continue one: answer a pending approval, reconcile, or resume
```

Ctrl-C at any pause keeps the workflow. `open` picks it up from where it stopped.

### API

```bash
uv run uvicorn autoflow.api:app --reload   # interactive docs at http://127.0.0.1:8000/docs
```

| Method and path | What it does |
|---|---|
| `POST /workflows` | Create a workflow from `{"request": "..."}`. Returns `201` with the proposed plan, paused for approval |
| `POST /workflows/{id}/answer` | Answer the pending pause with `{"answer": "...", "interrupt_id": "..."}` (plan, tool approval or reconcile) |
| `POST /workflows/{id}/resume` | Continue a `stopped` workflow from its last checkpoint |
| `GET /workflows/{id}` | Status, plan, results so far, the pending pause and its `interrupt_id` |
| `GET /workflows` | The 20 newest workflows |

Every workflow response has the same shape: `id`, `request`, `status`, `plan`, `results`, `pending` and `interrupt_id`, plus `error` when something went wrong. `pending.kind` is `plan`, `tool` or `reconcile`, so a client knows what it is being asked to approve.

```bash
curl -s -X POST localhost:8000/workflows -H 'Content-Type: application/json' \
  -d '{"request": "Summarise https://example.com into a note"}'
# then answer with the interrupt_id from the response
curl -s -X POST localhost:8000/workflows/<id>/answer -H 'Content-Type: application/json' \
  -d '{"answer": "yes", "interrupt_id": "<interrupt_id>"}'
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODEL` | `groq:openai/gpt-oss-20b` | `provider:model` for `init_chat_model`. Another provider needs its LangChain package installed |
| `GROQ_API_KEY` | none | Key for the default provider |
| `DATABASE_URL` | `postgresql://localhost:5432/autoflow` | The PostgreSQL database |
| `TOOL_TIMEOUT_SECONDS` | `30` | Limit for a single tool call |
| `LLM_TIMEOUT_SECONDS` | `60` | Limit for a single model request |

MCP servers are listed in [`mcp_servers.json`](mcp_servers.json), in `MultiServerMCPClient` format. Adding a server needs no code change. Per server, `env` lists the only variables it receives (`${VAR}` is expanded), and `"approval"` is `"annotations"` (the default) or `"always"`.

## Testing

```bash
uv run pytest     # needs PostgreSQL and the autoflow_test database
uv run pyright    # type check
```

The suite has 206 tests. It never calls a real model: a scripted fake model drives the graph.

The tests cover:
- crash and resume mid tool batch
- writes that time out after taking effect
- retries with growing delays
- stale and double approvals over the API
- migrations, upgrading and downgrading
- the real notes server over stdio

The tests always use `autoflow_test` and never touch the app database.

## Project layout

```
autoflow/
  graph.py        the LangGraph workflow, status, run_graph
  nodes.py        plan, approve, execute, tools and reconcile nodes; retry and failure rules
  ledger.py       the execution ledger (tool_executions)
  execution.py    one tool call: timeout, classification, retries
  mcp_client.py   starts the MCP servers from mcp_servers.json; approval policy, env scoping
  tools.py        read-only and safe-to-repeat checks
  api.py          FastAPI app
  db.py           SQLAlchemy models, connection pool, LangGraph checkpointer
  state.py  prompts.py  config.py
mcp_servers/notes_server.py   a standalone MCP server: search, read, save and delete notes
migrations/                   Alembic migrations
main.py                       CLI
tests/                        pytest suite
docs/superpowers/             design specs and one plan per phase
```

## Known limits

- **No authentication yet.** Anyone who can reach the API can create and approve workflows. Run it on localhost only until the security phase lands.
- **Single API worker.** The lock that prevents double execution lives in one process. More workers would need a PostgreSQL advisory lock or leases.
- **Requests block.** Creating or answering a workflow waits until it next pauses or ends.
- **Running or stopped?** A workflow running in another process looks `stopped`. `main.py open` asks before resuming for that reason; `POST /resume` can't ask.
- **Concurrent resumes of one workflow are unsupported.** The ledger still guarantees one row per call.
- **Ledger and checkpoint commit separately.** A database outage between the two leaves a `started` row, which the next resume treats as unknown and sends to reconciliation.
- **The fetch server trusts its annotations by default,** to keep the demo usable. Set `"approval": "always"` on it for untrusted use.
- **Alembic loads the app config,** so `LLM_MODEL` and `GROQ_API_KEY` must be set even to run a migration.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| Core graph | Plan, approve and execute in the CLI | Done |
| Persistence | PostgreSQL checkpointer and workflow history | Done |
| API | FastAPI with interrupt-bound approvals | Done |
| MCP tools | Config-driven MCP client, notes server, tool approvals, per-server policy | Done |
| Recovery | Model retries, resume of stopped workflows (CLI and API) | Done |
| Execution reliability | Alembic, execution ledger, tool timeouts and retries, reconciliation, idempotent tools, sync checkpoints, explicit failure outcomes | Done |
| Security and approvals | Tool allowlist and argument validation, output limits, blocking private addresses in fetch, API keys and roles, hash-bound approvals, audit log | Planned |
| Backend and database | Background worker with leases, `202` and polling, `Idempotency-Key`, stored lifecycle status | Planned |
| Observability | Structured logs with redaction, run events, token usage, health checks, failure tests | Planned |
| Production readiness | Docker and Compose, CI (ruff, pyright, pytest, migration drift), architecture docs | Planned |

The full plan, including the design decisions and acceptance criteria for each phase, is in [`docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md`](docs/superpowers/specs/2026-12-17-reliability-upgrade-roadmap.md).
