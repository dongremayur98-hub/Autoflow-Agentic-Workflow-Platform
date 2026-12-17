import sys
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from psycopg import OperationalError

from autoflow.db import add_workflow, init_db, list_workflows, pool
from autoflow.graph import graph, workflow_status
from autoflow.state import WorkflowState


def config_for(workflow_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": workflow_id}}


def drive(workflow_id: str, request: str | None = None):
    config = config_for(workflow_id)
    try:
        if request is not None:
            graph.invoke(WorkflowState(request=request), config)
        snapshot = graph.get_state(config)
        while snapshot.interrupts:
            print("\nProposed plan:")
            for i, step in enumerate(snapshot.interrupts[0].value["plan"], 1):
                print(f"  {i}. {step}")
            answer = ""
            while not answer:
                answer = input("\nApprove? (yes / no / or type changes)\n> ").strip()
            graph.invoke(Command(resume=answer), config)
            snapshot = graph.get_state(config)
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception as e:
        print(f"\nError: {e}")

    snapshot = graph.get_state(config)
    status = workflow_status(snapshot)
    if status == "awaiting approval":
        print(f"\nSaved. Continue with: uv run python main.py open {workflow_id}")
    elif status == "completed":
        for step, output in zip(snapshot.values["plan"], snapshot.values["results"]):
            print(f"\n## {step}\n{output}")
    else:
        print(f"\nWorkflow {status}.")


def new():
    request = input("What should the workflow do?\n> ").strip()
    workflow_id = uuid4().hex
    add_workflow(workflow_id, request)
    print(f"Workflow {workflow_id}")
    drive(workflow_id, request)


def history():
    workflows = list_workflows()
    if not workflows:
        print("No workflows yet.")
    for w in workflows:
        status = workflow_status(graph.get_state(config_for(w.id)))
        print(f"{w.id}  {w.created_at:%Y-%m-%d %H:%M}  {status:<17}  {w.request[:60]}")


def open_workflow(workflow_id: str):
    if workflow_status(graph.get_state(config_for(workflow_id))) == "not found":
        print("No workflow with that id.")
        return
    drive(workflow_id)


def main() -> int:
    args = sys.argv[1:]
    try:
        init_db()
        if not args:
            new()
        elif args[0] == "history":
            history()
        elif args[0] == "open" and len(args) == 2:
            open_workflow(args[1])
        else:
            print("Usage: uv run python main.py [history | open <id>]")
            return 2
    except OperationalError:
        print("Can't reach Postgres. Start it with: brew services start postgresql@16")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
    finally:
        pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
