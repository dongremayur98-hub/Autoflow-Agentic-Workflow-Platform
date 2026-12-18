# Deployment notes

Autoflow is production-minded, not a hosted product: this page says what to run, what to protect and what to back up. What is and is not verified is in [failure-scenarios.md](reference/failure-scenarios.md) and [known-limits.md](reference/known-limits.md).

> CI builds the image (non-root, no `.env` inside) and validates this Compose file. Nobody has yet run `docker compose up` and a workflow end to end on a Docker host, so treat the first run as a test.

## First start with Docker Compose

```bash
cp .env.example .env          # set GROQ_API_KEY (or the key of your LLM_MODEL provider) and POSTGRES_PASSWORD
docker compose up --build     # postgres, one-shot migrate, api on :8000, worker
docker compose run --rm api python -m autoflow.auth create alice admin   # prints the API key once
curl -s localhost:8000/ready
```

`api` and `worker` start only after `migrate` (`alembic upgrade head`) exits successfully. Only the API publishes a port.

## Topologies

| Setup | How | Use it for |
|---|---|---|
| One process | `RUN_EMBEDDED_WORKER=1` (default): the API also runs `WORKER_CONCURRENCY` worker loops | development, small demos |
| API plus workers | `RUN_EMBEDDED_WORKER=0` on the API; `python -m autoflow.worker` as separate processes (Compose does this) | anything shared; scale workers without touching the API |

Several API and worker processes can share one database: coordination is row locks, compare-and-set and leases, not process memory. A worker that dies mid-run is replaced once its lease (`LEASE_TTL_SECONDS`, default 60) expires.

**Connection budget:** each process opens at most `2 × DB_POOL_SIZE` connections (SQLAlchemy and the LangGraph saver each have a pool). Keep `processes × 2 × DB_POOL_SIZE` below PostgreSQL's `max_connections`.

## Secrets

- Secret: the LLM provider key, `DATABASE_URL` (it carries the password), `POSTGRES_PASSWORD`, API keys.
- Keep them in `.env` (git-ignored, excluded from the image by `.dockerignore`) or your orchestrator's secret store. Never bake them into an image or commit them.
- API keys are stored hashed; the key is shown once when created. There is no revoke or rotate command yet (see known limits): create a new actor and stop using the old key.
- Logs redact secrets, but treat logs as sensitive anyway.

## Migrations

Run `alembic upgrade head` (the `migrate` service does) before starting new code. The app refuses to start on a database that is behind its migrations, so a forgotten migration fails loudly instead of corrupting data. Migrations need no LLM settings.

## Backups

Back up the whole `autoflow` database with `pg_dump`. Checkpoints, the tool ledger, approvals and workflow rows must be restored together: restoring only some of them can leave a workflow whose ledger and graph state disagree. Test a restore before relying on it.

## Retention

```bash
python -m autoflow.retention 90     # delete finished workflows older than 90 days
```

It removes the workflow row, ledger, approvals, run events and checkpoints. `audit_events` is kept. Run it from a scheduler (cron, a Compose one-shot, a Kubernetes CronJob).

## Upgrading an MCP server

Server tools are pinned by schema hash in `mcp_servers.json`. After a deliberate upgrade, review the new tool descriptions, then print new pins with `python -m autoflow.policy hashes` and update the file. A changed tool whose hash does not match is not loaded.

The `notes` and `fetch` servers start as subprocesses (`uv run`, `uvx`), so the image ships `uv`. `fetch` downloads its package on first start and needs network then.

## Health checks

- `GET /health`: liveness, no key, no database.
- `GET /ready`: readiness, no key. Checks the database, and the MCP tools when workers are embedded. 503 when not ready. It cannot see a tool server that died after startup; restart the process.
