# Autoflow

**An agentic workflow platform that plans a business request, waits for a human to approve the plan, and then carries it out with MCP tools, pausing again before any tool call that could change something.**

Autoflow is built on LangGraph, LangChain, the Model Context Protocol (MCP), FastAPI and PostgreSQL. It focuses on what happens when an agent's actions have side effects:

- who approves them
- what happens when a tool times out halfway through a write
- how a crashed workflow resumes without doing anything twice

> **Status:** production-minded, not a hosted product. Every reliability claim below is backed by a named test (see [verified failure scenarios](#verified-failure-scenarios)). What is not covered is in [known limits](#known-limits).

## Why

An LLM that can call tools can also take actions nobody intended. Three problems make this hard:

- **Untrusted input steers the model.** A fetched web page can carry instructions. A third-party MCP server describes its own tools, and nothing proves that description is true.
- **Side effects don't roll back.** If a tool call times out, the write may or may not have happened. A blind retry can send the email twice. Giving up can lose the work.
- **Long workflows get interrupted.** Processes crash, people take hours to approve, and the same approval gets clicked twice.

Autoflow's rule is that **the LLM proposes and deterministic code decides**. Plain code, not the model, decides whether a call needs approval, whether it has already run, whether it may be retried and when the workflow stops.

## Features

- **Plan, approve, execute.** A plan is shown to a person first; every tool call that might change something needs a separate approval.
- **Approvals bound to content.** An approval is a database row tied to a hash of exactly what was shown. A stale, replayed, expired or wrong-payload decision is refused and audited.
- **Execution ledger.** Each tool call has one row before it runs, so a crash never repeats a write by accident. An unknown write outcome goes to a human (`retry`, `skip`, `done <what happened>`).
- **Background workers with leases.** The API returns `202`; workers claim workflows with a lease and a fencing token. A dead worker's workflow is taken over; a zombie worker's writes are refused. Several API and worker processes can share one database.
- **Untrusted tools.** Per-server approval policy, schema pinning by hash, argument validation, output limits, private-address blocking for `fetch`, and secrets scoped per server.
- **API keys and roles** (`requester`, `approver`, `admin`), with an append-only audit log.
- **Observability.** JSON logs with secret redaction, a per-workflow trace of every node, LLM call, tool call and retry, and token usage with optional cost.
- **Tested.** A scripted fake model drives the real graph against a real PostgreSQL; CI runs lint, types, migration drift and the suite on every push.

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
  C["Client<br/>curl / CLI"] --> A["API<br/>FastAPI"]
  A --> DB[("PostgreSQL")]
  W["Workers (1..N)"] --> DB
  W --> G["LangGraph graph"]
  G --> LLM["Chat model"]
  G --> M["MCP servers<br/>notes, fetch"]
```

The API records intent and returns `202`. Workers claim queued workflows, run the graph and store the result. All coordination (queue, leases, approvals, ledger) is rows in PostgreSQL. More diagrams, with the workflow state machine, the approval sequence and the ledger decision flow, are in [docs/architecture.md](docs/architecture.md).

## Safety and reliability design

### Approvals fail closed

- A tool call runs without approval only if its MCP annotations say `readOnlyHint: true`. A tool with no annotations is treated as a write.
- An approval carries a `payload_hash` of what was shown. The decision must echo it, and the call that runs must match it.
- A decision for an approval that is no longer the pending one gets `409` and approves nothing. A double click gets `409` instead of running the plan twice.

### MCP tools are untrusted

- **Read-only does not mean harmless.** A prompt-injected web page could get the model to search your notes (read-only, so no approval) and then `fetch` a URL that carries the results out. Output from untrusted servers taints the step, so later calls need approval.
- **Annotations are claims.** `"approval": "always"` on a server in `mcp_servers.json` ignores its annotations and asks before every call.
- **Schemas are pinned.** A tool whose name, description or schema hash no longer matches its pin in `mcp_servers.json` is not loaded.
- **Secrets are scoped per server.** A server receives only the variables listed under its `env`.
- **Tool failures are data.** An unknown tool, an exception or a server error becomes a message to the model and never crashes the workflow.

### Every tool call goes through an execution ledger

Each call gets one row in `tool_executions` before it runs, keyed by workflow, model message and position. When a step runs again, for example after a crash, the ledger decides:

| The call's row | Read-only or idempotent tool | Other writes |
|---|---|---|
| New | run | run |
| Already succeeded or failed permanently | reuse the stored result | reuse the stored result |
| Started but not finished, timed out, or failed transiently | run again with the same key | **ask a person** (reconcile) |

Timeouts apply to every call (30 s by default). Safe calls retry transient errors with backoff, at most 3 attempts. A write that times out is recorded as `outcome_unknown` and is never retried silently. A tool that accepts an `idempotency_key` argument is treated as safe to retry: the notes server's `save_note` returns the earlier note when it sees the same key.

## Getting started

### With Docker Compose

```bash
cp .env.example .env     # set GROQ_API_KEY and POSTGRES_PASSWORD
docker compose up --build
```

This starts PostgreSQL, runs the migrations once, then starts the API on port 8000 and a worker. Create an API key:

```bash
docker compose run --rm api python -m autoflow.auth create alice admin
```

The key is printed once. See [docs/deployment.md](docs/deployment.md) for topologies, secrets, backups and retention.

### Locally

Requirements: [uv](https://docs.astral.sh/uv/) (installs Python 3.12 and the dependencies; `uvx` runs the fetch server), PostgreSQL 16, and an API key for the chat model (the default needs a [Groq](https://console.groq.com/) key).

```bash
uv sync                          # create .venv with the locked dependencies
cp .env.example .env             # then set GROQ_API_KEY (and LLM_MODEL to switch provider)
createdb autoflow                # the app database
createdb autoflow_test           # the test database
uv run alembic upgrade head      # create or update the schema
uv run python -m autoflow.auth create alice admin
uv run uvicorn autoflow.api:app --reload   # interactive docs at http://127.0.0.1:8000/docs
```

The app checks the schema at startup. If the database is behind, it stops and tells you to run `alembic upgrade head`.

### Example session

```bash
KEY=<the key printed by auth create>

# 1. Create a workflow. Returns 202 with status "queued". The Idempotency-Key makes a retry safe.
curl -s -X POST localhost:8000/workflows \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -H 'Idempotency-Key: demo-1' \
  -d '{"request": "Summarise https://example.com into a note"}'

# 2. Poll until it pauses (waits up to 10 s for a change).
curl -s -H "Authorization: Bearer $KEY" "localhost:8000/workflows/<id>?wait=10"
# status "awaiting approval": "pending" holds the plan, plus approval_id and payload_hash

# 3. Approve the plan (approve, reject or revise), echoing approval_id and payload_hash.
curl -s -X POST localhost:8000/workflows/<id>/approvals/<approval_id> \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"decision": "approve", "payload_hash": "<payload_hash>"}'

# 4. Poll again. Each tool call that may change something pauses for its own approval.
#    When it is "completed", read what happened and what it cost:
curl -s -H "Authorization: Bearer $KEY" localhost:8000/workflows/<id>/trace
curl -s -H "Authorization: Bearer $KEY" localhost:8000/workflows/<id>/usage
```

Sending the same `Idempotency-Key` and body again returns `200` with the same workflow. A different body with that key returns `409`. Every error body is `{"code", "message", "request_id"}`.

| Method and path | What it does |
|---|---|
| `POST /workflows` | Queue a workflow from `{"request": "..."}`. `202`, or `200` for a repeated `Idempotency-Key` |
| `GET /workflows/{id}?wait=0..30` | Status, plan, results, the pending pause. `wait` long-polls while it is queued or running |
| `GET /workflows` | Your workflows, newest first (`status`, `limit`, `offset`) |
| `POST /workflows/{id}/approvals/{approval_id}` | Approve, reject or revise a plan or a tool batch (approver, admin) |
| `POST /workflows/{id}/reconcile` | Answer `retry`, `skip` or `done <text>` for an unknown write (approver, admin) |
| `POST /workflows/{id}/resume` | Continue a `stopped` workflow |
| `POST /workflows/{id}/cancel` | Cancel a workflow that is not running |
| `GET /workflows/{id}/trace`, `/usage` | Run events; token totals and cost |
| `GET /health`, `/ready` | Liveness and readiness (no key) |

Full detail: [docs/reference/api.md](docs/reference/api.md).

### CLI

```bash
uv run python main.py              # start a new workflow: describe it, then answer each pause
uv run python main.py history      # list workflows with their status
uv run python main.py open <id>    # continue one: answer a pending approval, reconcile, or resume
```

Ctrl-C at any pause keeps the workflow. `open` picks it up from where it stopped.

## Configuration

Set in `.env` (see [.env.example](.env.example), which comments each one).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODEL` | required (`.env.example` uses `groq:openai/gpt-oss-20b`) | `provider:model` for `init_chat_model`. Another provider needs its LangChain package installed |
| `GROQ_API_KEY` | none | Key for the default provider |
| `DATABASE_URL` | required (`.env.example` uses `postgresql://localhost:5432/autoflow`) | The PostgreSQL database |
| `TOOL_TIMEOUT_SECONDS` | `30` | Limit for a single tool call |
| `LLM_TIMEOUT_SECONDS` | `60` | Limit for a single model request |
| `TOOL_MAX_OUTPUT_BYTES` | `50000` | Largest tool result returned to the model |
| `APPROVAL_TTL_SECONDS` | `86400` | How long a pending approval stays decidable |
| `DB_POOL_SIZE` | `5` | Connections per pool; a process uses up to twice this |
| `LEASE_TTL_SECONDS` | `60` | How long a worker owns a running workflow without a heartbeat |
| `WORKER_POLL_SECONDS` | `1` | Sleep when nothing is runnable |
| `WORKER_CONCURRENCY` | `2` | Workflows one worker process runs at once |
| `RUN_EMBEDDED_WORKER` | `1` | `1`: the API also runs workers. `0`: run `python -m autoflow.worker` separately |
| `LOG_LEVEL` | `INFO` | Level for JSON logs on stderr |
| `MODEL_PRICES` | `{}` | USD per million tokens by model, for cost in `/usage`; unpriced means no cost |

`POSTGRES_PASSWORD` is read by Docker Compose only. MCP servers are listed in [`mcp_servers.json`](mcp_servers.json); adding one needs no code change. Per server, `env` lists the only variables it receives (`${VAR}` is expanded), and `"approval"` is `"annotations"` (the default) or `"always"`.

## Verified failure scenarios

[docs/reference/failure-scenarios.md](docs/reference/failure-scenarios.md) lists each failure the system is tested against and the test that proves it. A test fails if a named test goes missing. Examples:

- a worker killed after a write ran but before its checkpoint: another worker takes over and does not repeat the write
- a zombie worker whose lease was taken over: its ledger, approval and status writes are refused
- two people answering one approval at once: exactly one wins
- an MCP server killed during a write: the outcome is `outcome_unknown` and a human reconciles it
- every database connection killed between steps: the workflow still completes, once
- a secret inside an error message: never reaches logs, API bodies, run events or audit rows

## Testing

```bash
uv run pytest                                  # needs PostgreSQL and the autoflow_test database
uv run pytest --cov=autoflow --cov-report=term # coverage
uv run ruff check .                            # lint
uv run pyright                                 # types
```

The suite has 598 tests and measures 96% line coverage of `autoflow/`. It never calls a real model: a scripted fake model drives the graph. Tests always use `autoflow_test` and never touch the app database. The CI workflow (`.github/workflows/ci.yml`) is meant to run lint, pyright, the migrations plus a drift check and the suite against a PostgreSQL service, and to build the Docker image; its first run on GitHub is not yet confirmed green. Fixtures and conventions: [docs/reference/testing.md](docs/reference/testing.md).

## Project layout

```
autoflow/
  graph.py  nodes.py  state.py  prompts.py   the LangGraph workflow
  ledger.py  execution.py  tools.py          the execution ledger and one tool call
  approvals.py  policy.py  auth.py  audit.py approvals, tool policy, API keys, audit log
  workflows.py  service.py  worker.py        stored status, leases, run loop
  observability.py  runlog.py  tracing.py  usage.py   logs, run events, tokens
  mcp_client.py  db.py  models.py  config.py
  api/                                       FastAPI app, routes, auth dependencies
mcp_servers/notes_server.py   a standalone MCP server: search, read, save and delete notes
migrations/                   Alembic migrations
main.py                       CLI
tests/                        pytest suite
docs/                         architecture.md, deployment.md, reference/
Dockerfile  docker-compose.yml  .github/workflows/ci.yml
```

## Known limits

The full list is in [docs/reference/known-limits.md](docs/reference/known-limits.md). The ones that matter first:

- **No MCP reconnect.** A tool server that dies mid-run is classified and recorded correctly, but it stays dead until the process restarts, and `/ready` cannot see it.
- **Running workflows cannot be cancelled,** and a worker stopped mid-run leaves its workflow `running` until the lease expires (60 s by default).
- **No API key revoke or rotate command** yet, and no rate limiting.
- **Logs redact known secrets only.** Ledger rows and checkpoints still hold unredacted tool arguments and results.
- **No TLS, metrics endpoint or registry publishing.** Put the API behind your own proxy.
- **The Docker image and Compose file are untested.** They were written without Docker available; neither a green CI build nor a manual `docker compose up` is recorded yet.
