import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, StringConstraints

from autoflow.db import add_workflow, close_db, init_db, list_workflows
from autoflow.graph import config_for, graph, prepare_resume, workflow_status
from autoflow.mcp_client import close_tools, connect_tools
from autoflow.state import WorkflowState

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class NewWorkflow(BaseModel):
    request: NonEmpty


class Answer(BaseModel):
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
    await init_db(graph)
    await connect_tools()
    yield
    await close_tools()
    await close_db()


app = FastAPI(title="Autoflow", lifespan=lifespan)

# Ids executing in this process; the lock makes "check status, then mark running" one step.
running: set[str] = set()
running_lock = asyncio.Lock()


def status_of(workflow_id: str, snapshot: StateSnapshot) -> str:
    return "running" if workflow_id in running else workflow_status(snapshot)


async def workflow_out(workflow_id: str, error: str | None = None) -> WorkflowOut:
    snapshot = await graph.aget_state(config_for(workflow_id))
    return WorkflowOut(
        id=workflow_id,
        request=snapshot.values.get("request", ""),
        status=status_of(workflow_id, snapshot),
        plan=snapshot.values.get("plan", []),
        results=snapshot.values.get("results", []),
        pending=snapshot.interrupts[0].value if snapshot.interrupts else None,
        interrupt_id=snapshot.interrupts[0].id if snapshot.interrupts else None,
        error=error,
    )


async def claim(workflow_id: str, wanted: str, interrupt_id: str | None = None) -> None:
    async with running_lock:
        workflow = await workflow_out(workflow_id)
        if workflow.status == "not found":
            raise HTTPException(404, "Workflow not found")
        if workflow.status != wanted:
            raise HTTPException(409, f"Workflow is {workflow.status}, not {wanted}")
        # An answer approves only what the client was shown, not whatever is pending by the time it arrives.
        if interrupt_id is not None and interrupt_id != workflow.interrupt_id:
            raise HTTPException(409, "That approval is out of date; reload the workflow")
        running.add(workflow_id)


async def run(workflow_id: str, payload: WorkflowState | Command | None) -> WorkflowOut:
    running.add(workflow_id)
    error = None
    try:
        if payload is None:
            await prepare_resume(graph, config_for(workflow_id))
        await graph.ainvoke(payload, config_for(workflow_id))
    except Exception as e:
        error = str(e)
    finally:
        running.discard(workflow_id)
    return await workflow_out(workflow_id, error)


@app.post("/workflows", status_code=201)
async def create_workflow(body: NewWorkflow) -> WorkflowOut:
    workflow_id = uuid4().hex
    await add_workflow(workflow_id, body.request)
    return await run(workflow_id, WorkflowState(request=body.request))


@app.get("/workflows")
async def get_workflows() -> list[WorkflowSummary]:
    return [
        WorkflowSummary(
            id=w.id,
            request=w.request,
            status=status_of(w.id, await graph.aget_state(config_for(w.id))),
            created_at=w.created_at,
        )
        for w in await list_workflows()
    ]


@app.get("/workflows/{workflow_id}")
async def get_workflow(workflow_id: str) -> WorkflowOut:
    workflow = await workflow_out(workflow_id)
    if workflow.status == "not found":
        raise HTTPException(404, "Workflow not found")
    return workflow


@app.post("/workflows/{workflow_id}/answer")
async def answer_workflow(workflow_id: str, body: Answer) -> WorkflowOut:
    await claim(workflow_id, "awaiting approval", body.interrupt_id)
    return await run(workflow_id, Command(resume=body.answer))


@app.post("/workflows/{workflow_id}/resume")
async def resume_workflow(workflow_id: str) -> WorkflowOut:
    await claim(workflow_id, "stopped")
    return await run(workflow_id, None)
