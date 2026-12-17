PLANNER_PROMPT = """You are a planner for business workflows.
Break the request below into a short, ordered list of concrete steps.
Keep it to the fewest steps that fully complete the request.

Request: {request}
{revision}"""

REVISION_PROMPT = """
A reviewer rejected this earlier plan:
{plan}

Their feedback: {feedback}
Write a new plan that addresses the feedback."""

EXECUTOR_PROMPT = """You are carrying out one step of a business workflow.

Overall request: {request}

Results of earlier steps:
{previous}

Current step: {step}

Do this step now and reply with its result only."""
