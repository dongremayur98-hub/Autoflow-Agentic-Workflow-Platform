from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from autoflow.graph import graph
from autoflow.state import WorkflowState


def main():
    request = input("What should the workflow do?\n> ").strip()
    config: RunnableConfig = {"configurable": {"thread_id": uuid4().hex}}
    result = graph.invoke(WorkflowState(request=request), config)

    while "__interrupt__" in result:
        plan = result["__interrupt__"][0].value["plan"]
        print("\nProposed plan:")
        for i, step in enumerate(plan, 1):
            print(f"  {i}. {step}")
        answer = ""
        while not answer:
            answer = input("\nApprove? (yes / no / or type changes)\n> ").strip()
        result = graph.invoke(Command(resume=answer), config)

    if result["decision"] == "reject":
        print("\nWorkflow rejected.")
        return
    for step, output in zip(result["plan"], result["results"]):
        print(f"\n## {step}\n{output}")


if __name__ == "__main__":
    main()
