import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from alembic.config import Config
from alembic.script import ScriptDirectory
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from autoflow.config import DATABASE_URL, DB_POOL_SIZE

ROOT = Path(__file__).resolve().parent.parent

# hide_parameters keeps tool args and results out of DB error strings, which reach the API's `error` field.
engine = create_async_engine(
    DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1),
    hide_parameters=True,
    pool_size=DB_POOL_SIZE,
    max_overflow=0,
    # A pooled connection can be killed by a restart or a failover; pre-ping replaces it on checkout.
    pool_pre_ping=True,
)


async def check_connection(conn: AsyncConnection[DictRow]) -> None:
    await AsyncConnectionPool.check_connection(conn)  # pyright: ignore[reportArgumentType]  # only runs an empty query; the row type is irrelevant


# PostgresSaver requires autocommit and dict rows; prepare_threshold=0 avoids prepared-statement clashes across pooled connections.
pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
    DATABASE_URL,
    open=False,
    min_size=1,
    max_size=DB_POOL_SIZE,
    check=check_connection,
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


async def init_db() -> AsyncPostgresSaver:
    # One plain attempt first: a pool would retry in the background and flood the terminal with warnings.
    await (await psycopg.AsyncConnection.connect(DATABASE_URL, connect_timeout=5)).close()
    if pool.closed:
        await pool.open(wait=True, timeout=5)
    # Local import: workflows imports this module. The saver binds to the running event loop, so it's created here.
    from autoflow.workflows import FencedSaver

    checkpointer = FencedSaver(pool)
    await checkpointer.setup()
    await check_schema()
    return checkpointer


async def close_db() -> None:
    await pool.close()
    await engine.dispose()
