PLANNER_PROMPT = """You are a planner for business workflows.
Break the request below into a short, ordered list of concrete steps.
Keep it to the fewest steps that fully complete the request.
An assistant carries out each step. It can write text and use these tools:
{tools}
Only plan steps the assistant can do with these tools or by writing.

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

Do this step now. Use the tools when they help.
When the step is done, reply with its result only."""

FINISH_PROMPT = """You have used your tool budget for this step.
Reply now with the step's result from what you have."""
