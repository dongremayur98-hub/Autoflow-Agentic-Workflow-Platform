from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, StringConstraints

from autoflow.db import add_workflow, init_db, list_workflows, pool
from autoflow.graph import config_for, graph, workflow_status
from autoflow.state import WorkflowState

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class NewWorkflow(BaseModel):
    request: NonEmpty


class Answer(BaseModel):
    answer: NonEmpty


class WorkflowOut(BaseModel):
    id: str
    request: str
    status: str
    plan: list[str]
    results: list[str]
    error: str | None = None


class WorkflowSummary(BaseModel):
    id: str
    request: str
    status: str
    created_at: datetime


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield
    pool.close()


app = FastAPI(title="Autoflow", lifespan=lifespan)


def workflow_out(workflow_id: str, error: str | None = None) -> WorkflowOut:
    snapshot = graph.get_state(config_for(workflow_id))
    return WorkflowOut(
        id=workflow_id,
        request=snapshot.values.get("request", ""),
        status=workflow_status(snapshot),
        plan=snapshot.values.get("plan", []),
        results=snapshot.values.get("results", []),
        error=error,
    )


def run(workflow_id: str, payload: WorkflowState | Command) -> WorkflowOut:
    try:
        graph.invoke(payload, config_for(workflow_id))
    except Exception as e:
        return workflow_out(workflow_id, error=str(e))
    return workflow_out(workflow_id)


@app.post("/workflows", status_code=201)
def create_workflow(body: NewWorkflow) -> WorkflowOut:
    workflow_id = uuid4().hex
    add_workflow(workflow_id, body.request)
    return run(workflow_id, WorkflowState(request=body.request))


@app.get("/workflows")
def get_workflows() -> list[WorkflowSummary]:
    return [
        WorkflowSummary(
            id=w.id,
            request=w.request,
            status=workflow_status(graph.get_state(config_for(w.id))),
            created_at=w.created_at,
        )
        for w in list_workflows()
    ]


@app.get("/workflows/{workflow_id}")
def get_workflow(workflow_id: str) -> WorkflowOut:
    workflow = workflow_out(workflow_id)
    if workflow.status == "not found":
        raise HTTPException(404, "Workflow not found")
    return workflow


@app.post("/workflows/{workflow_id}/answer")
def answer_workflow(workflow_id: str, body: Answer) -> WorkflowOut:
    status = workflow_out(workflow_id).status
    if status == "not found":
        raise HTTPException(404, "Workflow not found")
    if status != "awaiting approval":
        raise HTTPException(409, f"Workflow is {status}, not awaiting approval")
    return run(workflow_id, Command(resume=body.answer))
