from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

StoredStatus = Literal[
    "queued", "running", "awaiting approval", "needs reconciliation", "stopped", "failed", "rejected", "completed", "cancelled"
]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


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


class TraceEvent(BaseModel):
    ts: datetime
    kind: str
    name: str
    status: str
    duration_ms: int | None
    run_attempt: int | None
    detail: dict


class TraceOut(BaseModel):
    workflow_id: str
    events: list[TraceEvent]
