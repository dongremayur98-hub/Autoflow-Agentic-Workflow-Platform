# Architecture

Four views of the same system. Detail lives in the [reference docs](reference/); each diagram links the one that holds it.

## Components

The API never runs a graph. It records intent in the `workflows` table and returns `202`. Workers claim rows with a lease and run the LangGraph graph. All coordination (queue, leases, fencing, approvals, the tool ledger) is rows in PostgreSQL, so any number of API and worker processes can share one database.

```mermaid
flowchart LR
  C["Client<br/>curl / CLI"] -->|"HTTP + API key"| A["API<br/>FastAPI"]
  A -->|"insert / enqueue / decide"| DB[("PostgreSQL<br/>workflows, approvals, tool_executions,<br/>audit_events, run_events, checkpoints")]
  W["Worker (1..N)<br/>claim, lease, heartbeat"] -->|"claim next queued<br/>fenced writes"| DB
  W --> G["LangGraph graph<br/>plan, approve, execute, tools"]
  G -->|"checkpoints"| DB
  G --> L["LLM provider<br/>init_chat_model"]
  G --> M1["MCP server: notes<br/>(stdio)"]
  G --> M2["MCP server: fetch<br/>(stdio, untrusted)"]
  M1 --> DB
  A -. "RUN_EMBEDDED_WORKER=1<br/>same process" .- W
```

The API and the workers scale independently. A worker that dies is replaced by any other worker once its lease expires. Detail: [workflow-runtime.md](reference/workflow-runtime.md).

## Workflow lifecycle

`workflows.status` is stored. Every change is a compare-and-set (`UPDATE ... WHERE status IN allowed_from`), so two processes cannot both move the same workflow.

```mermaid
stateDiagram-v2
  [*] --> queued: POST /workflows
  queued --> running: worker claims (lease, run_attempt + 1)
  running --> running: lease expired, another worker takes over
  running --> awaiting_approval: graph interrupts for a plan or tool batch
  running --> needs_reconciliation: a write's outcome is unknown
  running --> stopped: error, or Ctrl-C in the CLI; resumable
  running --> completed: every step has a result
  running --> failed: step failed
  running --> rejected: plan rejected
  awaiting_approval --> queued: decision recorded
  needs_reconciliation --> queued: retry / skip / done answer
  stopped --> queued: resume
  queued --> cancelled: cancel
  awaiting_approval --> cancelled: cancel
  needs_reconciliation --> cancelled: cancel
  stopped --> cancelled: cancel
  completed --> [*]
  failed --> [*]
  rejected --> [*]
  cancelled --> [*]
```

(`awaiting_approval` is the status `awaiting approval`; `needs_reconciliation` is `needs reconciliation`. Mermaid ids cannot contain spaces.) When a run ends, the worker derives the status from the checkpoint with `workflow_status(snapshot)` and stores it, but only if it still holds the fence. Detail: [workflow-runtime.md](reference/workflow-runtime.md), [graph.md](reference/graph.md).

## Approval sequence

An approval is a row bound to a hash of exactly what was shown to the person. A decision for a different payload, an old approval, or a second click is refused and audited.

```mermaid
sequenceDiagram
  participant U as Person
  participant A as API
  participant D as PostgreSQL
  participant W as Worker
  participant G as Graph
  W->>G: run
  G->>D: approvals.request(kind, payload hash)
  G-->>W: interrupt (approval_id, payload)
  W->>D: status = awaiting approval, release lease
  U->>A: GET /workflows/{id}
  A-->>U: pending interrupt + payload_hash
  U->>A: POST approve (approval_id, payload_hash)
  A->>D: approvals.decide (CAS, hash must match)
  A->>D: enqueue (awaiting approval to queued)
  A-->>U: 202
  W->>D: claim (lease)
  W->>G: resume with "decided"
  G->>D: read the approval row
  G->>G: execute only if the batch hash is approved
```

Detail: [security-and-approvals.md](reference/security-and-approvals.md).

## Tool call decision flow

A tool call is keyed by workflow, message and position. The ledger row is written before the call runs, so after a crash the code knows whether a call was started, finished or has an unknown outcome, and never repeats a write blindly.

```mermaid
flowchart TD
  S["tool call from the model"] --> AP{"approved?<br/>(read-only runs straight away,<br/>others need an approved batch)"}
  AP -->|"no"| DEN["denied: model told not to retry"]
  AP -->|"yes"| B["ledger.begin: insert row 'started'<br/>or load the existing row"]
  B --> N{"next_action"}
  N -->|"reuse<br/>(succeeded, failed_permanent, skipped)"| R["return the stored result"]
  N -->|"run<br/>(new row, retry_approved, or a safe call)"| X["execute_call<br/>timeout, idempotency key"]
  N -->|"reconcile<br/>(unsafe call not finished:<br/>started, failed_transient, outcome_unknown)"| U["outcome_unknown"]
  X --> O{"result"}
  O -->|"ok"| OK["succeeded"]
  O -->|"permanent error"| FP["failed_permanent"]
  O -->|"transient, safe call"| T{"attempts left?"}
  T -->|"yes"| X
  T -->|"no"| FT["failed_transient"]
  O -->|"transient, write call"| U
  U --> H["reconcile interrupt:<br/>retry / skip / done + what happened"]
  H --> B
```

Detail: [tools-and-execution.md](reference/tools-and-execution.md).
