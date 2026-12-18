import asyncio
import logging
from typing import Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from autoflow import approvals, audit, config, observability, workflows
from autoflow.graph import config_for, run_graph, workflow_status
from autoflow.models import Workflow
from autoflow.nodes import reconcile_answer
from autoflow.state import WorkflowState
from autoflow.workflows import Claim, Fence, LeaseLost

log = logging.getLogger("autoflow.service")

STORABLE = (
    workflows.AWAITING,
    workflows.RECONCILE,
    workflows.STOPPED,
    workflows.FAILED,
    workflows.REJECTED,
    workflows.COMPLETED,
)


CONFLICTS = {
    "stale": "The approval does not match what is pending; reload the workflow",
    "not_pending": "That approval was already decided",
    "expired": "That approval has expired; resume the workflow to close it",
}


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
    with observability.bind(workflow_id=fence.workflow_id, run_attempt=fence.attempt):
        return await run_bound(graph, claim)


async def run_bound(graph: CompiledStateGraph, claim: Claim) -> tuple[str, str | None] | None:
    fence = claim.fence
    log.info("run started (owner %s)", fence.owner)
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
        log.warning("run lost its lease")
        return None
    except Exception as e:
        # Class name only: a message can carry tool args, URLs or tokens.
        error_code = audit.safe_label(type(e).__name__)
        log.error("run failed: %s", error_code)
        await audit.record("run_failed", workflow_id=fence.workflow_id, error_class=error_code)
    status = workflow_status(await graph.aget_state(run_config))
    if status not in STORABLE:
        # "not found": nothing was checkpointed. After an error it is resumable from scratch; without one it is a bug.
        status, error_code = (workflows.STOPPED, error_code) if error_code else (workflows.FAILED, "NoState")
    log.info("run ended with status %s", status)
    return status, error_code


async def run_claimed(graph: CompiledStateGraph, claim: Claim) -> str | None:
    run = asyncio.create_task(run_graph_once(graph, claim))
    beat = asyncio.create_task(heartbeat_loop(claim.fence))
    try:
        await asyncio.wait({run, beat}, return_when=asyncio.FIRST_COMPLETED)
        if not run.done():
            log.warning("lease lost: heartbeat ended, cancelling run of %s", claim.fence.workflow_id)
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


async def stored(workflow_id: str) -> Workflow:
    row = await workflows.get(workflow_id)
    if row is None:
        raise ServiceError("not_found", "workflow_not_found", "Workflow not found")
    return row


async def pending_interrupt(graph: CompiledStateGraph, workflow_id: str) -> tuple[dict, str | None]:
    snapshot = await graph.aget_state(config_for(workflow_id))
    if not snapshot.interrupts:
        return {}, None
    interrupt = snapshot.interrupts[0]
    return interrupt.value if isinstance(interrupt.value, dict) else {}, interrupt.id


async def decide_approval(
    graph: CompiledStateGraph,
    workflow_id: str,
    approval_id: str,
    decision: str,
    payload_hash: str,
    feedback: str,
    actor_name: str,
) -> None:
    approval = await approvals.get(approval_id)
    if decision == "revise" and approval and approval.workflow_id == workflow_id and approval.kind == approvals.TOOL_BATCH:
        raise ServiceError("invalid", "tool_approval_not_revisable", "A tool approval can be approved or rejected, not revised")

    async def refuse(reason: str) -> None:
        label = audit.safe_label(approval_id)
        await audit.record("approval_refused", workflow_id=workflow_id, actor=actor_name, approval_id=label, reason=reason)

    row = await stored(workflow_id)
    if row.status != workflows.AWAITING:
        # Read again: a concurrent decider may have settled the row since it was read above.
        now = await approvals.get(approval_id)
        replayed = now is not None and now.workflow_id == workflow_id and now.status != approvals.PENDING
        await refuse("replayed" if replayed else "not_awaiting_approval")
        raise ServiceError("conflict", "not_awaiting_approval", f"Workflow is {row.status}, not awaiting approval")
    pending, _ = await pending_interrupt(graph, workflow_id)
    if pending.get("approval_id") != approval_id:
        await refuse("stale_approval_id")
        raise ServiceError("conflict", "stale_approval_id", "That approval is out of date")
    try:
        await approvals.decide(approval_id, workflow_id, decision, payload_hash, actor_name, feedback)
    except approvals.ApprovalConflict as e:
        await refuse(e.reason)
        raise ServiceError("conflict", f"approval_{e.reason}", CONFLICTS[e.reason]) from None
    except approvals.ApprovalNotFound:
        raise ServiceError("not_found", "approval_not_found", "Approval not found") from None
    await audit.record("approval_decided", workflow_id=workflow_id, actor=actor_name, approval_id=approval_id, decision=decision)
    if not await workflows.enqueue(workflow_id, (workflows.AWAITING,), "decided"):
        # The decision stands; something else (a resume or a cancel) moved the workflow first.
        now = await stored(workflow_id)
        raise ServiceError("conflict", "not_awaiting_approval", f"Workflow is {now.status}, not awaiting approval")


async def answer_reconcile(graph: CompiledStateGraph, workflow_id: str, answer: str, interrupt_id: str, actor_name: str) -> None:
    row = await stored(workflow_id)
    if row.status != workflows.RECONCILE:
        raise ServiceError("conflict", "not_awaiting_reconciliation", f"Workflow is {row.status}, not needs reconciliation")
    # An answer applies only to what the client was shown, not whatever is pending by the time it arrives.
    _, current = await pending_interrupt(graph, workflow_id)
    if interrupt_id != current:
        raise ServiceError("conflict", "stale_interrupt_id", "That approval is out of date; reload the workflow")
    # The attempt read with the status: a run in between could pause again on a new prompt this answer never saw.
    if not await workflows.enqueue(workflow_id, (workflows.RECONCILE,), answer, expected_attempt=row.run_attempt):
        raise ServiceError("conflict", "stale_interrupt_id", "That approval is out of date; reload the workflow")
    parsed = reconcile_answer(answer)
    # Only the decision word: the rest of a `done` answer is free text and may hold anything.
    await audit.record("reconcile_decided", workflow_id=workflow_id, actor=actor_name, decision=parsed[0] if parsed else "invalid")


async def approval_settled(pending: dict) -> bool:
    approval_id = pending.get("approval_id")
    row = await approvals.get(approval_id) if approval_id else None
    return row is not None and row.status != approvals.PENDING


async def resume(graph: CompiledStateGraph, workflow_id: str) -> None:
    row = await stored(workflow_id)
    pending, interrupt_id = await pending_interrupt(graph, workflow_id) if row.status == workflows.AWAITING else ({}, None)
    if row.status == workflows.STOPPED:
        allowed_from, value = (workflows.STOPPED,), None
    elif row.status == workflows.AWAITING and interrupt_id is None:
        # Nothing paused behind the row (a write from a run that lost its lease): re-running pauses it again.
        allowed_from, value = (workflows.AWAITING,), None
    elif row.status == workflows.AWAITING and await approval_settled(pending):
        # The approval node reads its decision from the row; the resume value only wakes it.
        allowed_from, value = (workflows.AWAITING,), "decided"
    else:
        raise ServiceError("conflict", "not_stopped", f"Workflow is {row.status}, not stopped")
    if not await workflows.enqueue(workflow_id, allowed_from, value):
        now = await stored(workflow_id)
        raise ServiceError("conflict", "not_stopped", f"Workflow is {now.status}, not stopped")


async def cancel(workflow_id: str, actor_name: str) -> None:
    if not await workflows.cancel(workflow_id):
        row = await stored(workflow_id)
        raise ServiceError("conflict", "not_cancellable", f"Workflow is {row.status} and can't be cancelled")
    await audit.record("workflow_cancelled", workflow_id=workflow_id, actor=actor_name)
