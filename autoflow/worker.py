import asyncio
import logging
import signal
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph

from autoflow import config, observability, service, workflows
from autoflow.db import close_db, init_db
from autoflow.graph import build_graph
from autoflow.mcp_client import close_tools, connect_tools

log = logging.getLogger("autoflow.worker")


async def run_once(graph: CompiledStateGraph, owner: str) -> bool:
    claim = await workflows.claim_next(owner, config.LEASE_TTL_SECONDS)
    if claim is None:
        return False
    await service.run_claimed(graph, claim)
    return True


async def sleep_or_stop(stop: asyncio.Event) -> None:
    # Waiting on the event (not sleeping) makes shutdown prompt.
    try:
        await asyncio.wait_for(stop.wait(), config.WORKER_POLL_SECONDS)
    except TimeoutError:
        pass


async def work_loop(graph: CompiledStateGraph, owner: str, stop: asyncio.Event) -> None:
    while not stop.is_set():
        ran = False
        try:
            ran = await run_once(graph, owner)
        except Exception:
            # A bad run must not kill the loop; the lease expires and the workflow is retried.
            log.exception("worker iteration failed (owner %s)", owner)
        if not ran:
            await sleep_or_stop(stop)


async def run_forever(graph: CompiledStateGraph, owner_prefix: str, stop: asyncio.Event) -> None:
    loops = [work_loop(graph, f"{owner_prefix}-{n}", stop) for n in range(config.WORKER_CONCURRENCY)]
    await asyncio.gather(*loops)


async def main() -> None:
    observability.configure_logging()
    graph = build_graph(await init_db())
    stop = asyncio.Event()
    try:
        await connect_tools()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        print(f"Worker started ({config.WORKER_CONCURRENCY} loops). Ctrl-C to stop.")
        await run_forever(graph, f"worker-{uuid4().hex[:8]}", stop)
    finally:
        await close_tools()
        await close_db()


if __name__ == "__main__":
    asyncio.run(main())
