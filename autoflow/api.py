import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, StringConstraints

from autoflow import approvals, audit
from autoflow.auth import Actor, find_actor
from autoflow.db import add_workflow, close_db, get_workflow, init_db, list_workflows
from autoflow.graph import build_graph, config_for, run_graph, workflow_status
from autoflow.mcp_client import close_tools, connect_tools
from autoflow.nodes import reconcile_answer
from autoflow.state import WorkflowState

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

SEES_ALL = ("approver", "admin")

CONFLICTS = {
    "stale": "The approval does not match what is pending; reload the workflow",
    "not_pending": "That approval was already decided",
    "expired": "That approval has expired; resume the workflow to close it",
}


class NewWorkflow(BaseModel):
    request: NonEmpty


class Decision(BaseModel):
    decision: Literal["approve", "reject", "revise"]
    payload_hash: str
    feedback: str = ""


class ReconcileAnswer(BaseModel):
    answer: NonEmpty
    interrupt_id: str


class WorkflowOut(BaseModel):
    id: str
    request: str
    status: str
    plan: list[str]
    results: list[str]
    pending: dict | None = None
    interrupt_id: str | None = None
    error: str | None = None


class WorkflowSummary(BaseModel):
    id: str
    request: str
    status: str
    created_at: datetime


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = build_graph(await init_db())
    await connect_tools()
    yield
    await close_tools()
    await close_db()


app = FastAPI(title="Autoflow", lifespan=lifespan)


def get_graph(request: Request) -> CompiledStateGraph:
    return request.app.state.graph


Graph = Annotated[CompiledStateGraph, Depends(get_graph)]

# Ids executing in this process; the lock makes "check status, then mark running" one step.
running: set[str] = set()
running_lock = asyncio.Lock()


async def current_actor(authorization: str | None = Header(None)) -> Actor:
    scheme, _, key = (authorization or "").partition(" ")
    if not authorization:
        reason = "missing header"
    elif scheme.lower() != "bearer" or not key.strip():
        reason = "not a bearer token"
    else:
        actor = await find_actor(key.strip())
        if actor is not None:
            return actor
        reason = "unknown key"
    await audit.record("auth_failed", reason=reason)
    raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})


CurrentActor = Annotated[Actor, Depends(current_actor)]


async def require_role(actor: Actor, *roles: str, workflow_id: str | None = None) -> None:
    if actor.role not in roles:
        await audit.record("forbidden", workflow_id=workflow_id, actor=actor.name, needed=list(roles))
        raise HTTPException(403, "Your role can't do this")


async def ensure_visible(actor: Actor, workflow_id: str) -> None:
    if actor.role in SEES_ALL:
        return
    row = await get_workflow(workflow_id)
    # 404, not 403: a requester can't tell someone else's workflow from one that doesn't exist.
    if row is None or row.owner_actor_id != actor.id:
        raise HTTPException(404, "Workflow not found")


def status_of(workflow_id: str, snapshot: StateSnapshot) -> str:
    return "running" if workflow_id in running else workflow_status(snapshot)


async def workflow_out(graph: CompiledStateGraph, workflow_id: str, error: str | None = None) -> WorkflowOut:
    snapshot = await graph.aget_state(config_for(workflow_id))
    return WorkflowOut(
        id=workflow_id,
        request=snapshot.values.get("request", ""),
        status=status_of(workflow_id, snapshot),
        plan=snapshot.values.get("plan", []),
        results=snapshot.values.get("results", []),
        pending=snapshot.interrupts[0].value if snapshot.interrupts else None,
        interrupt_id=snapshot.interrupts[0].id if snapshot.interrupts else None,
        error=error or snapshot.values.get("error") or None,
    )


async def approval_settled(workflow: WorkflowOut) -> bool:
    approval_id = (workflow.pending or {}).get("approval_id")
    row = await approvals.get(approval_id) if approval_id else None
    return row is not None and row.status != approvals.PENDING


async def claim(
    graph: CompiledStateGraph, workflow_id: str, wanted: tuple[str, ...], interrupt_id: str | None = None, settled_approval: bool = False
) -> WorkflowOut:
    async with running_lock:
        workflow = await workflow_out(graph, workflow_id)
        if workflow.status == "not found":
            raise HTTPException(404, "Workflow not found")
        # A decided or expired approval whose resume never happened can only be finished by resuming.
        settled = settled_approval and workflow.status == "awaiting approval" and await approval_settled(workflow)
        if workflow.status not in wanted and not settled:
            raise HTTPException(409, f"Workflow is {workflow.status}, not {wanted[0]}")
        # An answer applies only to what the client was shown, not whatever is pending by the time it arrives.
        if interrupt_id is not None and interrupt_id != workflow.interrupt_id:
            raise HTTPException(409, "That approval is out of date; reload the workflow")
        running.add(workflow_id)
        return workflow


async def run(graph: CompiledStateGraph, workflow_id: str, payload: WorkflowState | Command | None) -> WorkflowOut:
    running.add(workflow_id)
    error = None
    try:
        await run_graph(graph, payload, config_for(workflow_id))
    except Exception as e:
        error = str(e)
    finally:
        running.discard(workflow_id)
    return await workflow_out(graph, workflow_id, error)


@app.post("/workflows", status_code=201)
async def create_workflow(body: NewWorkflow, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    workflow_id = uuid4().hex
    await add_workflow(workflow_id, body.request, owner_actor_id=actor.id)
    return await run(graph, workflow_id, WorkflowState(request=body.request))


@app.get("/workflows")
async def get_workflows(actor: CurrentActor, graph: Graph) -> list[WorkflowSummary]:
    owner = None if actor.role in SEES_ALL else actor.id
    return [
        WorkflowSummary(
            id=w.id,
            request=w.request,
            status=status_of(w.id, await graph.aget_state(config_for(w.id))),
            created_at=w.created_at,
        )
        for w in await list_workflows(owner_actor_id=owner)
    ]


@app.get("/workflows/{workflow_id}")
async def read_workflow(workflow_id: str, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await ensure_visible(actor, workflow_id)
    workflow = await workflow_out(graph, workflow_id)
    if workflow.status == "not found":
        raise HTTPException(404, "Workflow not found")
    return workflow


@app.post("/workflows/{workflow_id}/approvals/{approval_id}")
async def decide_approval(workflow_id: str, approval_id: str, body: Decision, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await require_role(actor, *SEES_ALL, workflow_id=workflow_id)
    await ensure_visible(actor, workflow_id)
    row = await approvals.get(approval_id)
    # Checked before claiming, so a refused request never holds the workflow.
    if body.decision == "revise" and row and row.workflow_id == workflow_id and row.kind == approvals.TOOL_BATCH:
        raise HTTPException(422, "A tool approval can be approved or rejected, not revised")

    async def refuse(reason: str) -> None:
        label = audit.safe_label(approval_id)
        await audit.record("approval_refused", workflow_id=workflow_id, actor=actor.name, approval_id=label, reason=reason)

    try:
        workflow = await claim(graph, workflow_id, ("awaiting approval",))
    except HTTPException as e:
        if e.status_code == 409:
            # Read again: a concurrent decider may have settled the row since it was read above.
            now = await approvals.get(approval_id)
            replayed = now is not None and now.workflow_id == workflow_id and now.status != approvals.PENDING
            await refuse("replayed" if replayed else "not_awaiting_approval")
        raise
    try:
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
    except BaseException:
        running.discard(workflow_id)
        raise
    return await run(graph, workflow_id, Command(resume="decided"))


@app.post("/workflows/{workflow_id}/reconcile")
async def reconcile_workflow(workflow_id: str, body: ReconcileAnswer, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await require_role(actor, *SEES_ALL, workflow_id=workflow_id)
    await ensure_visible(actor, workflow_id)
    await claim(graph, workflow_id, ("needs reconciliation",), body.interrupt_id)
    parsed = reconcile_answer(body.answer)
    try:
        # Only the decision word: the rest of a `done` answer is free text and may hold anything.
        await audit.record(
            "reconcile_decided", workflow_id=workflow_id, actor=actor.name, decision=parsed[0] if parsed else "invalid"
        )
    except BaseException:
        running.discard(workflow_id)
        raise
    return await run(graph, workflow_id, Command(resume=body.answer))


@app.post("/workflows/{workflow_id}/resume")
async def resume_workflow(workflow_id: str, actor: CurrentActor, graph: Graph) -> WorkflowOut:
    await ensure_visible(actor, workflow_id)
    workflow = await claim(graph, workflow_id, ("stopped",), settled_approval=True)
    # The approval node reads its decision from the row; the resume value only wakes it.
    payload = Command(resume="decided") if workflow.status == "awaiting approval" else None
    return await run(graph, workflow_id, payload)
