# Known limits

Reference for Autoflow, split out of [CLAUDE.md](../../CLAUDE.md). Sections below are unchanged from there.

## Known limits carried into phase 4 and later
- **Error text in checkpoints:** LangGraph persists a failed node's exception (message included) in its `checkpoint_writes` table. Our audit rows and workflow columns only ever carry the class name.
- **Fail-open default:** `workflows.list_workflows(owner_actor_id=None)` returns every workflow; the callers (CLI history, `SEES_ALL` roles) rely on it.
- **Time:** An approval nobody tries to decide never leaves `pending` (no expiry sweep).
- **Output shaping:** non-text blocks (images, resources) from untrusted tools skip the byte cap and the fence.
- **Timeouts:** `policy.resolve` has no timeout, and `check_call` runs outside the tool timeout.
- **Policy parser gaps:** a tool whose pin mismatches skips the unknown-argument check until re-pinned; `"sha256": null`, `"schemes": []` and `timeout_s: Infinity` are still accepted. A policy change between pause and resume makes `approvals.request` raise `ValueError` ("different payload").
- **NULs:** the ledger strips NULs from stored results but not from the first-run `ToolMessage`. A pending approval whose payload had a NUL, created before the hash change, raises "different payload" on re-request (dev databases only).
- **Auth:** every unauthenticated request writes an `auth_failed` audit row; there is no rate limiting.
- **DB role:** the app role can `TRUNCATE` and `DROP TRIGGER` on `audit_events`; role separation is phase 6.

Status at the end of phase 3: branch `phase-3-security` (HEAD `3a481a3`), 397 tests passing, `uv run pyright` 0 errors. Manual check still to do by hand: no key gives 401 on the API; the CLI approval prompt shows the reason for each call. (Current status: see `## Status` in CLAUDE.md.)

## Known limits after phase 4 (backend and database)
These are the plan's deliberate deviations; see the roadmap's Phase 4 section.
- **Retention is manual and partial:** `python -m autoflow.retention <days>` deletes finished workflows and what hangs off them; nothing runs it on a schedule, and `audit_events` (append-only) is never pruned.
- **FKs make `workflows` the parent:** `tool_executions` and `approvals` reference it with `ON DELETE CASCADE` (migration 0007, which fails if orphan rows exist: delete them first). Tests that use bare thread ids get a `workflows` row from the `database` fixture's wrappers around `ledger.begin` and `approvals.request`.
- **The checkpoint fence is not atomic:** `FencedSaver` checks the fence in its own transaction just before the checkpoint write, so a zombie that loses its lease inside that window of milliseconds can still append one checkpoint. The ledger keeps it from repeating a tool call, and the next owner's run is the one whose status is stored.
- **Shutdown waits for lease expiry:** no worker releases a lease early. A worker stopped mid-run leaves its workflow `running` for up to `LEASE_TTL_SECONDS` (60) before another worker takes it over.
- **Cancel:** only when not `running` (409 otherwise); there is no cooperative stop for a live run. A pending approval of a cancelled workflow stays `pending` (it can no longer be decided).
- **Lost enqueue after a decision:** a crash between recording a decision and enqueueing leaves `awaiting approval` with a decided row; `POST .../resume` (or `main.py open`) finishes it. No automatic sweep.
- **`resume_value` is cleared at claim:** a worker that dies right after claiming loses a reconcile answer; the human is asked again. Approval decisions live in their row and are never lost.
- **Existing rows were backfilled `stopped`** by migration `0006` (their real status needs the checkpoint, which SQL can't read); `POST .../resume` or `main.py open` re-derives it.
- **Pagination is offset-based** (`limit`, `offset`); a row inserted between pages shifts the next page. `?wait=` polls the table every 0.2 s (no LISTEN/NOTIFY) and there is no cap on concurrent waiting requests.
- **Heartbeat on a DB blip:** one failed heartbeat query cancels a healthy run (it is retried after the lease expires).

## Known limits after phase 5 (observability and failure tests)
- **No MCP reconnect:** an MCP stdio server that dies mid-run makes the call fail as `ClosedResourceError` (transient). A read ends `failed_transient` after its retries and the model sees the error; a write ends `outcome_unknown` and the workflow asks for reconciliation. The dead server stays dead until the process is restarted, and `/ready` cannot see it (it only checks that the tools were connected at startup).
- **`run_events` is lossy by design:** a failed insert is logged (`run event dropped`) and the run goes on. It has no foreign key to `workflows`; `retention` deletes the rows of purged workflows, and rows for a thread that never had a `workflows` row are never deleted.
- **Logs redact known secrets and patterns only:** environment values ending `_API_KEY`, `_TOKEN`, `_SECRET`, the `DATABASE_URL` password, bearer tokens, URL credentials and `key=value` pairs. Free text a tool or provider returns is not scrubbed. Ledger rows and LangGraph checkpoints still hold unredacted tool args and results (phase 3 carry-over).
- **Killing connections inside a running query:** a connection killed while a statement is executing still fails that statement; pre-ping only protects the next checkout.
- **Reconcile answer window:** a crash after `ledger.resolve` but before the reconcile checkpoint is written loses a later, different human answer (the earlier answer stands). Fixing it means changing how reconciliation records answers, so it was not done in phase 5.
- **Run events are not fenced:** a zombie worker can still write `run_events` (under its stale `run_attempt`) until its run is cancelled; the attempt number tells them apart.
- **Redaction gaps:** env names ending `_KEY` or `_PASSWORD` (for example `AWS_SECRET_ACCESS_KEY`, `PGPASSWORD`), `Authorization: Basic`, a lowercase `bearer`, and the second word of a quoted multi-word password are not matched; a source line like `token = x` in a traceback is redacted as a false positive.
- **`/ready` under load:** its 2 s timeout includes waiting for a pooled connection, so a saturated pool reads as not ready; it does not check the checkpointer pool. The CLI (`main.py`) does not call `configure_logging`.

## Known limits after phase 6 (production and portfolio readiness)
- **Docker is built by CI, not yet exercised by hand:** the image and Compose file were written on a machine without Docker. A manual `docker compose up` and the README `curl` session on a Docker host are still to be recorded.
- **No API key revoke or rotate command:** `python -m autoflow.auth` only has `create`. Make a new actor and stop using the old key.
- **No TLS, metrics endpoint, image publishing or orchestrator manifests.** Run the API behind your own proxy.
- **`fetch` needs network on first start:** the MCP server is fetched with `uvx` into the container user's home, which is not a volume, so a rebuilt container downloads it again.
- **CI does not enforce a coverage threshold** and does not run the Compose stack, only builds the image.
- **Lint scope:** ruff checks rules E and F only; there is no formatter or import sorting.
