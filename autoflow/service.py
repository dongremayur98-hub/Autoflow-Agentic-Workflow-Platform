import asyncio
from typing import Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from autoflow import audit, config, workflows
from autoflow.graph import config_for, run_graph, workflow_status
from autoflow.state import WorkflowState
from autoflow.workflows import Claim, Fence, LeaseLost

STORABLE = (
    workflows.AWAITING,
    workflows.RECONCILE,
    workflows.STOPPED,
    workflows.FAILED,
    workflows.REJECTED,
    workflows.COMPLETED,
)


class ServiceError(Exception):
    def __init__(self, kind: Literal["not_found", "conflict", "invalid"], code: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.code = code
        self.message = message


async def heartbeat_loop(fence: Fence) -> None:
    # Returns (instead of looping) when the lease is gone; the caller treats that as lost.
    while True:
        await asyncio.sleep(config.LEASE_TTL_SECONDS / 3)
        if not await workflows.heartbeat(fence, config.LEASE_TTL_SECONDS):
            return


async def run_graph_once(graph: CompiledStateGraph, claim: Claim) -> tuple[str, str | None] | None:
    fence = claim.fence
    run_config = config_for(fence.workflow_id, fence)
    if not (await graph.aget_state(run_config)).values:
        payload = WorkflowState(request=claim.workflow.request)
    elif claim.resume_value is not None:
        payload = Command(resume=claim.resume_value)
    else:
        payload = None
    error_code = None
    try:
        await run_graph(graph, payload, run_config)
    except LeaseLost:
        return None
    except Exception as e:
        # Class name only: a message can carry tool args, URLs or tokens.
        error_code = audit.safe_label(type(e).__name__)
        await audit.record("run_failed", workflow_id=fence.workflow_id, error_class=error_code)
    status = workflow_status(await graph.aget_state(run_config))
    if status not in STORABLE:
        # "not found": nothing was checkpointed. After an error it is resumable from scratch; without one it is a bug.
        status, error_code = (workflows.STOPPED, error_code) if error_code else (workflows.FAILED, "NoState")
    return status, error_code


async def run_claimed(graph: CompiledStateGraph, claim: Claim) -> str | None:
    run = asyncio.create_task(run_graph_once(graph, claim))
    beat = asyncio.create_task(heartbeat_loop(claim.fence))
    try:
        await asyncio.wait({run, beat}, return_when=asyncio.FIRST_COMPLETED)
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            beat.result()
            return None
        outcome = run.result()
        if outcome is None:
            return None
        status, error_code = outcome
        if not await workflows.finish(claim.fence, status, error_code):
            return None
        return status
    finally:
        # Also covers our own cancellation: neither child may outlive the call.
        for task in (run, beat):
            task.cancel()
        await asyncio.gather(run, beat, return_exceptions=True)


async def run_now(
    graph: CompiledStateGraph,
    workflow_id: str,
    owner: str,
    *,
    allowed_from: tuple[str, ...],
    resume_value: str | None = None,
) -> str | None:
    claim = await workflows.claim(workflow_id, owner, config.LEASE_TTL_SECONDS, allowed_from, resume_value)
    if claim is None:
        return None
    return await run_claimed(graph, claim)
