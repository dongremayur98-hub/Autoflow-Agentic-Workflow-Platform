import asyncio
import json
import sys
import threading
from uuid import uuid4

from langgraph.types import Command
from psycopg import OperationalError

from autoflow.db import SchemaOutOfDate, add_workflow, close_db, init_db, list_workflows
from autoflow.graph import config_for, graph, run_graph, workflow_status
from autoflow.mcp_client import ToolServerError, close_tools, connect_tools
from autoflow.state import WorkflowState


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
            print(f"  {call['name']}({json.dumps(call['args'])})")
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


async def drive(workflow_id: str, request: str | None = None):
    config = config_for(workflow_id)
    try:
        if request is not None:
            await run_graph(graph, WorkflowState(request=request), config)
        elif workflow_status(await graph.aget_state(config)) == "stopped":
            # A stopped-looking workflow may still be running in another terminal or the API; only the user can tell.
            prompt = "\nThis workflow stopped. Resume it? Say no if it may still be running elsewhere. (yes / no)\n> "
            if (await ask(prompt)).strip().lower() in ("yes", "y"):
                await run_graph(graph, None, config)
        snapshot = await graph.aget_state(config)
        while snapshot.interrupts:
            prompt = show_pending(snapshot.interrupts[0].value)
            answer = ""
            while not answer:
                answer = (await ask(prompt)).strip()
            await run_graph(graph, Command(resume=answer), config)
            snapshot = await graph.aget_state(config)
    except (KeyboardInterrupt, EOFError):
        pass
    except asyncio.CancelledError:
        uncancel()
    except Exception as e:
        print(f"\nError: {e}")

    snapshot = await graph.aget_state(config)
    status = workflow_status(snapshot)
    if status in ("awaiting approval", "needs reconciliation"):
        print(f"\nSaved. Continue with: uv run python main.py open {workflow_id}")
    elif status == "completed":
        for step, output in zip(snapshot.values["plan"], snapshot.values["results"]):
            print(f"\n## {step}\n{output}")
    elif status == "stopped":
        print(f"\nWorkflow stopped. Resume with: uv run python main.py open {workflow_id}")
    elif status == "failed":
        print(f"\nWorkflow failed: {snapshot.values.get('error') or 'it ended without a result for every step'}")
    else:
        print(f"\nWorkflow {status}.")


async def new():
    request = (await ask("What should the workflow do?\n> ")).strip()
    workflow_id = uuid4().hex
    await add_workflow(workflow_id, request)
    print(f"Workflow {workflow_id}")
    await drive(workflow_id, request)


async def history():
    workflows = await list_workflows()
    if not workflows:
        print("No workflows yet.")
    for w in workflows:
        status = workflow_status(await graph.aget_state(config_for(w.id)))
        print(f"{w.id}  {w.created_at:%Y-%m-%d %H:%M}  {status:<20}  {w.request[:60]}")


async def open_workflow(workflow_id: str):
    if workflow_status(await graph.aget_state(config_for(workflow_id))) == "not found":
        print("No workflow with that id.")
        return
    await drive(workflow_id)


async def run(args: list[str]) -> int:
    try:
        await init_db(graph)
        if not args:
            await connect_tools()
            await new()
        elif args[0] == "history":
            await history()
        elif args[0] == "open" and len(args) == 2:
            await connect_tools()
            await open_workflow(args[1])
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
