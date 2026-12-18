import asyncio
import logging
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Query, Response
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import text

from autoflow import config, mcp_client, runlog, service, usage, workflows
from autoflow.api.deps import SEES_ALL, CurrentActor, Graph, ensure_visible, require_role
from autoflow.api.schemas import (
    Decision,
    NewWorkflow,
    ReconcileAnswer,
    StoredStatus,
    TraceEvent,
    TraceOut,
    WorkflowOut,
    WorkflowSummary,
)
from autoflow.db import session
from autoflow.graph import config_for
from autoflow.models import Workflow

WAIT_POLL_SECONDS = 0.2
MAX_KEY_LENGTH = 128
READY_TIMEOUT_SECONDS = 2

log = logging.getLogger(__name__)

router = APIRouter()


async def workflow_out(graph: CompiledStateGraph, row: Workflow) -> WorkflowOut:
    snapshot = await graph.aget_state(config_for(row.id))
    values = snapshot.values or {}
    interrupt = snapshot.interrupts[0] if snapshot.interrupts else None
    stopped = None
    # Only a stopped row is resumable, so only there does the hint apply.
    if row.error_code and row.status == workflows.STOPPED:
        stopped = f"Run stopped ({row.error_code}); resume to retry"
    return WorkflowOut(
        id=row.id,
        request=row.request,
        status=row.status,
        plan=values.get("plan", []),
        results=values.get("results", []),
        pending=interrupt.value if interrupt else None,
        interrupt_id=interrupt.id if interrupt else None,
        error=values.get("error") or stopped,
    )


async def current_out(graph: CompiledStateGraph, workflow_id: str) -> WorkflowOut:
    row = await workflows.get(workflow_id)
    if row is None:
        raise HTTPException(404, "Workflow not found")
    return await workflow_out(graph, row)


@router.post("/workflows", status_code=202)
async def create_workflow(
    body: NewWorkflow,
    actor: CurrentActor,
    graph: Graph,
    response: Response,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> WorkflowOut:
    key = None if idempotency_key is None else idempotency_key.strip()
    if key is not None and not 1 <= len(key) <= MAX_KEY_LENGTH:
        raise HTTPException(422, f"Idempotency-Key must be 1 to {MAX_KEY_LENGTH} characters")
    row, created = await workflows.create(uuid4().hex, body.request, owner_actor_id=actor.id, idempotency_key=key)
    if not created:
        # Replaying the old workflow would silently drop the new request.
        if row.request != body.request:
            raise HTTPException(409, "That Idempotency-Key was already used for a different request")
        response.status_code = 200
    return await workflow_out(graph, row)


@router.get("/workflows")
async def get_workflows(
    actor: CurrentActor,
    status: StoredStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[WorkflowSummary]:
    owner = None if actor.role in SEES_ALL else actor.id
    rows = await workflows.list_workflows(limit, offset, owner_actor_id=owner, status=status)
    return [WorkflowSummary(id=w.id, request=w.request, status=w.status, created_at=w.created_at) for w in rows]


@router.get("/workflows/{workflow_id}")
async def read_workflow(
    workflow_id: str, actor: CurrentActor, graph: Graph, wait: Annotated[float, Query(ge=0, le=30)] = 0
) -> WorkflowOut:
    row = await ensure_visible(actor, workflow_id)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait
    while row.status in (workflows.QUEUED, workflows.RUNNING) and loop.time() < deadline:
        await asyncio.sleep(min(WAIT_POLL_SECONDS, deadline - loop.time()))
        row = await ensure_visible(actor, workflow_id)
    return await workflow_out(graph, row)


@router.post("/workflows/{workflow_id}/approvals/{approval_id}", status_code=202)
async def decide_approval(
    workflow_id: str, approval_id: str, body: Decision, actor: CurrentActor, graph: Graph
) -> WorkflowOut:
    await require_role(actor, *SEES_ALL, workflow_id=workflow_id)
    await ensure_visible(actor, workflow_id)
    await service.decide_approval(
        graph, workflow_id, approval_id, body.decision, body.payload_hash, body.feedback, actor.name
    )
    return await current_out(graph, workflow_id)


@router.post("/workflows/{workflow_id}/reconcile", status_code=202)
async def reconcile_workflow(workflow_id: str, body: ReconcileAnswer, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await require_role(actor, *SEES_ALL, workflow_id=workflow_id)
    await ensure_visible(actor, workflow_id)
    await service.answer_reconcile(graph, workflow_id, body.answer, body.interrupt_id, actor.name)
    return await current_out(graph, workflow_id)


@router.post("/workflows/{workflow_id}/resume", status_code=202)
async def resume_workflow(workflow_id: str, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await ensure_visible(actor, workflow_id)
    await service.resume(graph, workflow_id)
    return await current_out(graph, workflow_id)


@router.post("/workflows/{workflow_id}/cancel", status_code=202)
async def cancel_workflow(workflow_id: str, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await ensure_visible(actor, workflow_id)
    await service.cancel(workflow_id, actor.name)
    return await current_out(graph, workflow_id)


@router.get("/workflows/{workflow_id}/trace")
async def read_trace(
    workflow_id: str,
    actor: CurrentActor,
    limit: Annotated[int, Query(ge=1, le=1000)] = 500,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TraceOut:
    await ensure_visible(actor, workflow_id)
    rows = await runlog.events(workflow_id, limit, offset)
    events = [
        TraceEvent(
            ts=e.ts, kind=e.kind, name=e.name, status=e.status, duration_ms=e.duration_ms, run_attempt=e.run_attempt, detail=e.detail
        )
        for e in rows
    ]
    return TraceOut(workflow_id=workflow_id, events=events)


@router.get("/workflows/{workflow_id}/usage")
async def read_usage(workflow_id: str, actor: CurrentActor) -> dict:
    await ensure_visible(actor, workflow_id)
    return usage.summarize(await runlog.events(workflow_id, limit=100_000))


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


async def check_database() -> None:
    async with asyncio.timeout(READY_TIMEOUT_SECONDS):
        async with session() as s:
            await s.execute(text("SELECT 1"))


@router.get("/ready")
async def ready() -> dict:
    checks = {}
    try:
        await check_database()
        checks["database"] = "ok"
    except Exception as e:
        # Class only: a driver error can carry the connection string.
        log.warning("readiness: database check failed (%s)", type(e).__name__)
        checks["database"] = "failed"
    if config.RUN_EMBEDDED_WORKER:
        checks["tools"] = "ok" if mcp_client.stack is not None else "failed"
    else:
        checks["tools"] = "skipped"
    failed = [name for name, result in checks.items() if result == "failed"]
    if failed:
        raise HTTPException(503, f"Not ready: {', '.join(failed)}")
    return {"status": "ready", "checks": checks}
