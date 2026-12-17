import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from alembic.config import Config
from alembic.script import ScriptDirectory
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import select, text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from autoflow.config import DATABASE_URL, DB_POOL_SIZE
from autoflow.models import Workflow

ROOT = Path(__file__).resolve().parent.parent

# hide_parameters keeps tool args and results out of DB error strings, which reach the API's `error` field.
engine = create_async_engine(
    DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1),
    hide_parameters=True,
    pool_size=DB_POOL_SIZE,
    max_overflow=0,
)

# PostgresSaver requires autocommit and dict rows; prepare_threshold=0 avoids prepared-statement clashes across pooled connections.
pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
    DATABASE_URL,
    open=False,
    min_size=1,
    max_size=DB_POOL_SIZE,
    kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
)


@asynccontextmanager
async def session() -> AsyncIterator[AsyncSession]:
    async with AsyncSession(engine, expire_on_commit=False) as s:
        try:
            yield s
            await s.commit()
        except BaseException:
            await s.rollback()
            raise


class SchemaOutOfDate(Exception):
    pass


def head_revision() -> str:
    head = ScriptDirectory.from_config(Config(ROOT / "alembic.ini")).get_current_head()
    if head is None:
        raise SchemaOutOfDate("No migrations found in migrations/versions")
    return head


async def check_schema() -> None:
    fix = SchemaOutOfDate("Database schema is out of date. Run: uv run alembic upgrade head")
    async with engine.connect() as conn:
        try:
            current = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar()
        except ProgrammingError:
            raise fix from None
    if current != await asyncio.to_thread(head_revision):
        raise fix


async def init_db(graph: CompiledStateGraph) -> None:
    # One plain attempt first: a pool would retry in the background and flood the terminal with warnings.
    await (await psycopg.AsyncConnection.connect(DATABASE_URL, connect_timeout=5)).close()
    if pool.closed:
        await pool.open(wait=True, timeout=5)
    # AsyncPostgresSaver binds to the running event loop, so it's created here rather than at import.
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    graph.checkpointer = checkpointer
    await check_schema()


async def close_db() -> None:
    await pool.close()
    await engine.dispose()


async def add_workflow(workflow_id: str, request: str, owner_actor_id: int | None = None) -> None:
    async with session() as s:
        s.add(Workflow(id=workflow_id, request=request, owner_actor_id=owner_actor_id))


async def get_workflow(workflow_id: str) -> Workflow | None:
    async with session() as s:
        return await s.get(Workflow, workflow_id)


async def list_workflows(limit: int = 20, owner_actor_id: int | None = None) -> list[Workflow]:
    query = select(Workflow).order_by(Workflow.created_at.desc()).limit(limit)
    if owner_actor_id is not None:
        query = query.where(Workflow.owner_actor_id == owner_actor_id)
    async with session() as s:
        result = await s.scalars(query)
        return list(result)
