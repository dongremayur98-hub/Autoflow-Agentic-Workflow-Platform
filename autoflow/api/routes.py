import asyncio
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Query, Response
from langgraph.graph.state import CompiledStateGraph

from autoflow import approvals, audit, service, workflows
from autoflow.api.deps import SEES_ALL, CurrentActor, Graph, ensure_visible, require_role
from autoflow.api.schemas import Decision, NewWorkflow, ReconcileAnswer, WorkflowOut, WorkflowSummary
from autoflow.graph import config_for
from autoflow.models import Workflow
from autoflow.nodes import reconcile_answer

WAIT_POLL_SECONDS = 0.2
MAX_KEY_LENGTH = 128

CONFLICTS = {
    "stale": "The approval does not match what is pending; reload the workflow",
    "not_pending": "That approval was already decided",
    "expired": "That approval has expired; resume the workflow to close it",
}

router = APIRouter()


async def workflow_out(graph: CompiledStateGraph, row: Workflow) -> WorkflowOut:
    snapshot = await graph.aget_state(config_for(row.id))
    values = snapshot.values or {}
    interrupt = snapshot.interrupts[0] if snapshot.interrupts else None
    stopped = f"Run stopped ({row.error_code}); resume to retry" if row.error_code else None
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
    status: str | None = None,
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


async def approval_settled(workflow: WorkflowOut) -> bool:
    approval_id = (workflow.pending or {}).get("approval_id")
    row = await approvals.get(approval_id) if approval_id else None
    return row is not None and row.status != approvals.PENDING


async def expect_status(
    graph: CompiledStateGraph,
    workflow_id: str,
    wanted: tuple[str, ...],
    interrupt_id: str | None = None,
    settled_approval: bool = False,
) -> WorkflowOut:
    workflow = await current_out(graph, workflow_id)
    # A decided or expired approval whose resume never happened can only be finished by resuming.
    settled = settled_approval and workflow.status == workflows.AWAITING and await approval_settled(workflow)
    if workflow.status not in wanted and not settled:
        raise HTTPException(409, f"Workflow is {workflow.status}, not {wanted[0]}")
    # An answer applies only to what the client was shown, not whatever is pending by the time it arrives.
    if interrupt_id is not None and interrupt_id != workflow.interrupt_id:
        raise HTTPException(409, "That approval is out of date; reload the workflow")
    return workflow


async def run(
    graph: CompiledStateGraph, workflow_id: str, allowed_from: tuple[str, ...], resume_value: str | None = None
) -> WorkflowOut:
    # The lease claim inside run_now is what stops two requests running one workflow.
    owner = f"api-{uuid4().hex[:8]}"
    await service.run_now(graph, workflow_id, owner, allowed_from=allowed_from, resume_value=resume_value)
    return await current_out(graph, workflow_id)


@router.post("/workflows/{workflow_id}/approvals/{approval_id}")
async def decide_approval(
    workflow_id: str, approval_id: str, body: Decision, actor: CurrentActor, graph: Graph
) -> WorkflowOut:
    await require_role(actor, *SEES_ALL, workflow_id=workflow_id)
    await ensure_visible(actor, workflow_id)
    row = await approvals.get(approval_id)
    if body.decision == "revise" and row and row.workflow_id == workflow_id and row.kind == approvals.TOOL_BATCH:
        raise HTTPException(422, "A tool approval can be approved or rejected, not revised")

    async def refuse(reason: str) -> None:
        label = audit.safe_label(approval_id)
        await audit.record("approval_refused", workflow_id=workflow_id, actor=actor.name, approval_id=label, reason=reason)

    try:
        workflow = await expect_status(graph, workflow_id, (workflows.AWAITING,))
    except HTTPException as e:
        if e.status_code == 409:
            # Read again: a concurrent decider may have settled the row since it was read above.
            now = await approvals.get(approval_id)
            replayed = now is not None and now.workflow_id == workflow_id and now.status != approvals.PENDING
            await refuse("replayed" if replayed else "not_awaiting_approval")
        raise
    if (workflow.pending or {}).get("approval_id") != approval_id:
        await refuse("stale_approval_id")
        raise HTTPException(409, "That approval is out of date")
    try:
        await approvals.decide(approval_id, workflow_id, body.decision, body.payload_hash, actor.name, body.feedback)
    except approvals.ApprovalConflict as e:
        await refuse(e.reason)
        raise HTTPException(409, CONFLICTS[e.reason]) from None
    except approvals.ApprovalNotFound:
        raise HTTPException(404, "Approval not found") from None
    await audit.record(
        "approval_decided", workflow_id=workflow_id, actor=actor.name, approval_id=approval_id, decision=body.decision
    )
    return await run(graph, workflow_id, (workflows.AWAITING,), "decided")


@router.post("/workflows/{workflow_id}/reconcile")
async def reconcile_workflow(workflow_id: str, body: ReconcileAnswer, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await require_role(actor, *SEES_ALL, workflow_id=workflow_id)
    await ensure_visible(actor, workflow_id)
    await expect_status(graph, workflow_id, (workflows.RECONCILE,), body.interrupt_id)
    parsed = reconcile_answer(body.answer)
    # Only the decision word: the rest of a `done` answer is free text and may hold anything.
    await audit.record(
        "reconcile_decided", workflow_id=workflow_id, actor=actor.name, decision=parsed[0] if parsed else "invalid"
    )
    return await run(graph, workflow_id, (workflows.RECONCILE,), body.answer)


@router.post("/workflows/{workflow_id}/resume")
async def resume_workflow(workflow_id: str, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await ensure_visible(actor, workflow_id)
    workflow = await expect_status(graph, workflow_id, (workflows.STOPPED,), settled_approval=True)
    # The approval node reads its decision from the row; the resume value only wakes it.
    if workflow.status == workflows.AWAITING:
        return await run(graph, workflow_id, (workflows.AWAITING,), "decided")
    return await run(graph, workflow_id, (workflows.STOPPED,))
