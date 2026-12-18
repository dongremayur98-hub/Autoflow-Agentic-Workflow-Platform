from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class Plan(BaseModel):
    steps: list[str] = Field(
        description="Ordered list of concrete actions; each one can be done on its own and in sequence."
    )


class WorkflowState(BaseModel):
    request: str
    plan: list[str] = []
    decision: str = ""  # "approve" | "reject" | "revise"
    feedback: str = ""
    results: list[str] = []
    messages: Annotated[list[AnyMessage], add_messages] = []  # the current step's tool conversation
    tool_rounds: int = 0
    outcome: Literal["", "failed", "needs_reconciliation"] = ""
    error: str = ""
    tainted: bool = False  # untrusted content has entered this workflow; never reset
    approval_round: int = 0  # part of each approval id, so every approval the workflow asks for gets its own row
