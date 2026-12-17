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
