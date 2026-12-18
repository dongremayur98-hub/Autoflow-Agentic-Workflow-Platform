from alembic.config import Config
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from autoflow import approvals

# Set by the `app_graph` fixture in conftest.
app_graph: CompiledStateGraph | None = None


async def answer_pending(
    config: RunnableConfig, text: str, actor: str = "test", graph: CompiledStateGraph | None = None
) -> dict:
    graph = graph or app_graph
    if graph is None:
        raise AssertionError("no graph: use the app_graph fixture or pass graph=")
    snapshot = await graph.aget_state(config)
    if not snapshot.interrupts:
        raise AssertionError("nothing is waiting for an answer")
    pending = snapshot.interrupts[0].value
    if pending["kind"] == "reconcile":
        return await graph.ainvoke(Command(resume=text), config, durability="sync")
    answer = text.strip()
    if answer.lower() in ("yes", "y"):
        decision = "approve"
    elif answer.lower() in ("no", "n") or pending["kind"] == "tool":
        decision = "reject"
    else:
        decision = "revise"
    workflow_id = config.get("configurable", {})["thread_id"]
    # Same as the CLI: only free text is feedback, so a plain "no" carries none.
    feedback = "" if answer.lower() in ("yes", "y", "no", "n") else answer
    await approvals.decide(pending["approval_id"], workflow_id, decision, pending["payload_hash"], actor, feedback)
    # The resume value only wakes the node: it reads the decision from the approvals row.
    return await graph.ainvoke(Command(resume="decided"), config, durability="sync")


def alembic_config(ini) -> Config:
    config = Config(ini)
    # fileConfig would replace the root log handlers, which breaks caplog and our JSON logging.
    config.attributes["configure_logger"] = False
    return config
