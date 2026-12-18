import asyncio
import json
import os
import sys
import threading
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from psycopg import OperationalError

from autoflow import approvals, audit, workflows
from autoflow.db import SchemaOutOfDate, close_db, init_db
from autoflow.graph import build_graph, config_for
from autoflow.mcp_client import ToolServerError, close_tools, connect_tools
from autoflow.nodes import reconcile_answer
from autoflow.service import run_now


async def ask(prompt: str) -> str:
    # input() blocks its thread; in a daemon thread Ctrl-C can cancel the wait at once instead of after Enter.
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[str] = loop.create_future()

    def deliver(line: str | None, error: BaseException | None):
        if answer.done():
            return
        if error is not None:
            answer.set_exception(error)
        else:
            answer.set_result(line or "")

    def read():
        # Pass values as arguments: a closure over `e` breaks, as Python deletes it when the except block ends.
        try:
            loop.call_soon_threadsafe(deliver, input(prompt), None)
        except BaseException as e:
            loop.call_soon_threadsafe(deliver, None, e)

    threading.Thread(target=read, daemon=True).start()
    return await answer


def show_pending(pending: dict) -> str:
    if pending["kind"] == "reconcile":
        print("\nThese actions may or may not have run; the workflow can't tell:")
        for call in pending["calls"]:
            print(f"  {call['tool']}({json.dumps(call['args'])})")
        return "\nWhat happened? (retry / skip / done <what the result was>)\n> "
    if pending["kind"] == "tool":
        print("\nThe workflow wants to run:")
        for call in pending["tool_calls"]:
            why = f"  — {call['why']}" if call.get("why") else ""
            print(f"  {call['name']}({json.dumps(call['args'])}){why}")
        return "\nAllow? (yes / or say why not)\n> "
    print("\nProposed plan:")
    for i, step in enumerate(pending["plan"], 1):
        print(f"  {i}. {step}")
    return "\nApprove? (yes / no / or type changes)\n> "


def uncancel():
    # Ctrl-C under asyncio.run cancels the task; clearing that lets the status report and cleanup still await.
    task = asyncio.current_task()
    if task:
        task.uncancel()


async def decide_pending(workflow_id: str, pending: dict) -> str:
    row = await approvals.get(pending["approval_id"])
    if row is None:
        print("That approval no longer exists.")
        return "stop"
    # Decided or expired earlier: the node reads the row, so just wake it.
    if row.status != approvals.PENDING:
        return "resume"
    prompt = show_pending(pending)
    answer = ""
    while not answer:
        answer = (await ask(prompt)).strip()
    feedback = ""
    if answer.lower() in ("yes", "y"):
        decision = "approve"
    elif answer.lower() in ("no", "n"):
        decision = "reject"
    else:
        decision = "revise" if pending["kind"] == "plan" else "reject"
        feedback = answer
    try:
        await approvals.decide(pending["approval_id"], workflow_id, decision, pending["payload_hash"], "cli", feedback)
    except approvals.ApprovalConflict as e:
        print(f"That approval can't be decided: {e.reason}")
        return "again"
    except approvals.ApprovalNotFound:
        print("That approval no longer exists.")
        return "stop"
    await audit.record(
        "approval_decided", workflow_id=workflow_id, actor="cli", approval_id=pending["approval_id"], decision=decision
    )
    return "resume"


async def release(workflow_id: str, owner: str):
    # Ctrl-C leaves a live lease behind; give it back so the next `open` doesn't have to wait it out.
    row = await workflows.get(workflow_id)
    if row and row.status == workflows.RUNNING and row.lease_owner == owner:
        await workflows.finish(workflows.Fence(workflow_id, owner, row.run_attempt), workflows.STOPPED)


async def drive(graph: CompiledStateGraph, workflow_id: str, request: str | None = None):
    config = config_for(workflow_id)
    owner = f"cli-{os.getpid()}"
    busy = False
    try:
        if request is not None:
            await workflows.create(workflow_id, request)
            await run_now(graph, workflow_id, owner, allowed_from=(workflows.QUEUED,))
        else:
            row = await workflows.get(workflow_id)
            if row and row.status == workflows.STOPPED:
                prompt = "\nThis workflow stopped. Resume it? (yes / no)\n> "
                if (await ask(prompt)).strip().lower() in ("yes", "y"):
                    await run_now(graph, workflow_id, owner, allowed_from=(workflows.STOPPED,))
            elif row and row.status == workflows.RUNNING:
                # A claim succeeds only when the lease has expired; otherwise someone is running it.
                await run_now(graph, workflow_id, owner, allowed_from=())
        row = await workflows.get(workflow_id)
        if row and row.status == workflows.RUNNING and row.lease_owner != owner:
            print(f"Workflow is running (owner {row.lease_owner}); try again later.")
            busy = True
        while not busy and row and row.status in (workflows.AWAITING, workflows.RECONCILE):
            snapshot = await graph.aget_state(config)
            if not snapshot.interrupts:
                break
            pending = snapshot.interrupts[0].value
            if pending["kind"] == "reconcile":
                answer = ""
                while not answer:
                    answer = (await ask(show_pending(pending))).strip()
                parsed = reconcile_answer(answer)
                # Only the decision word: the rest of a `done` answer is free text and may hold anything.
                await audit.record(
                    "reconcile_decided", workflow_id=workflow_id, actor="cli", decision=parsed[0] if parsed else "invalid"
                )
                await run_now(graph, workflow_id, owner, allowed_from=(workflows.RECONCILE,), resume_value=answer)
            else:
                outcome = await decide_pending(workflow_id, pending)
                if outcome == "stop":
                    break
                if outcome == "resume":
                    await run_now(graph, workflow_id, owner, allowed_from=(workflows.AWAITING,), resume_value="decided")
            row = await workflows.get(workflow_id)
    except (KeyboardInterrupt, EOFError):
        pass
    except asyncio.CancelledError:
        uncancel()
    except Exception as e:
        print(f"\nError: {e}")
    if busy:
        return

    await release(workflow_id, owner)
    row = await workflows.get(workflow_id)
    status = row.status if row else "not found"
    if status in (workflows.AWAITING, workflows.RECONCILE):
        print(f"\nSaved. Continue with: uv run python main.py open {workflow_id}")
    elif status == workflows.COMPLETED:
        values = (await graph.aget_state(config)).values
        for step, output in zip(values["plan"], values["results"]):
            print(f"\n## {step}\n{output}")
    elif status == workflows.STOPPED:
        if row and row.error_code:
            print(f"\nError: {row.error_code}")
        print(f"\nWorkflow stopped. Resume with: uv run python main.py open {workflow_id}")
    elif status == workflows.FAILED:
        values = (await graph.aget_state(config)).values
        print(f"\nWorkflow failed: {values.get('error') or 'it ended without a result for every step'}")
    else:
        print(f"\nWorkflow {status}.")


async def new(graph: CompiledStateGraph):
    request = (await ask("What should the workflow do?\n> ")).strip()
    workflow_id = uuid4().hex
    print(f"Workflow {workflow_id}")
    await drive(graph, workflow_id, request)


async def history():
    rows = await workflows.list_workflows()
    if not rows:
        print("No workflows yet.")
    for w in rows:
        print(f"{w.id}  {w.created_at:%Y-%m-%d %H:%M}  {w.status:<20}  {w.request[:60]}")


async def open_workflow(graph: CompiledStateGraph, workflow_id: str):
    if await workflows.get(workflow_id) is None:
        print("No workflow with that id.")
        return
    await drive(graph, workflow_id)


async def run(args: list[str]) -> int:
    try:
        graph = build_graph(await init_db())
        if not args:
            await connect_tools()
            await new(graph)
        elif args[0] == "history":
            await history()
        elif args[0] == "open" and len(args) == 2:
            await connect_tools()
            await open_workflow(graph, args[1])
        else:
            print("Usage: uv run python main.py [history | open <id>]")
            return 2
    except OperationalError:
        print("Can't reach Postgres. Start it with: brew services start postgresql@16")
        return 1
    except SchemaOutOfDate as e:
        print(e)
        return 1
    except ToolServerError as e:
        print(f"Can't start an MCP server: {e}")
        return 1
    except (KeyboardInterrupt, EOFError, asyncio.CancelledError) as e:
        if isinstance(e, asyncio.CancelledError):
            uncancel()
        print("\nCancelled.")
    finally:
        await close_tools()
        await close_db()
    return 0


def main() -> int:
    return asyncio.run(run(sys.argv[1:]))


if __name__ == "__main__":
    sys.exit(main())
