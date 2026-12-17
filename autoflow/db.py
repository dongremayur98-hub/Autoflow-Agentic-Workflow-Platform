from datetime import datetime
from pathlib import Path

import psycopg
from alembic.config import Config
from alembic.script import ScriptDirectory
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import BigInteger, Boolean, ForeignKey, Identity, Integer, Text, func, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from autoflow.config import DATABASE_URL

ROOT = Path(__file__).resolve().parent.parent

# hide_parameters keeps tool args and results out of DB error strings, which reach the API's `error` field.
engine = create_async_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1), hide_parameters=True)

# PostgresSaver requires autocommit and dict rows; prepare_threshold=0 avoids prepared-statement clashes across pooled connections.
pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
    DATABASE_URL,
    open=False,
    kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
)


class Base(DeclarativeBase):
    pass


class SchemaOutOfDate(Exception):
    pass


# Skip tables that exist in the database but not in our models (LangGraph's checkpoint tables, the notes table).
def include_in_migrations(obj, name, type_, reflected, compare_to) -> bool:
    return not (type_ == "table" and reflected and compare_to is None)


class Actor(Base):
    __tablename__ = "actors"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    role: Mapped[str] = mapped_column(Text)
    key_hash: Mapped[str] = mapped_column(Text, unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Workflow(Base):
    __tablename__ = "workflows"

    id: Mapped[str] = mapped_column(primary_key=True)
    request: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    owner_actor_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("actors.id", ondelete="SET NULL"), nullable=True
    )


class ToolExecution(Base):
    __tablename__ = "tool_executions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    workflow_id: Mapped[str] = mapped_column(Text, index=True)
    idempotency_key: Mapped[str] = mapped_column(Text, unique=True)
    step_index: Mapped[int] = mapped_column(Integer)
    tool_name: Mapped[str] = mapped_column(Text)
    args_hash: Mapped[str] = mapped_column(Text)
    args: Mapped[dict] = mapped_column(JSONB)
    write: Mapped[bool] = mapped_column(Boolean)
    status: Mapped[str] = mapped_column(Text)
    attempt: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    result: Mapped[object | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    ts: Mapped[datetime] = mapped_column(server_default=func.now())
    kind: Mapped[str] = mapped_column(Text)
    workflow_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    actor: Mapped[str | None] = mapped_column(Text, nullable=True)
    detail: Mapped[dict] = mapped_column(JSONB, default=dict, server_default=text("'{}'::jsonb"))


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    workflow_id: Mapped[str] = mapped_column(Text, index=True)
    kind: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSONB)
    payload_hash: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    requested_at: Mapped[datetime] = mapped_column(server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column()
    decided_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(nullable=True)
    feedback: Mapped[str] = mapped_column(Text, default="", server_default="")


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
    if current != head_revision():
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
    async with AsyncSession(engine) as session:
        session.add(Workflow(id=workflow_id, request=request, owner_actor_id=owner_actor_id))
        await session.commit()


async def get_workflow(workflow_id: str) -> Workflow | None:
    async with AsyncSession(engine, expire_on_commit=False) as session:
        return await session.get(Workflow, workflow_id)


async def list_workflows(limit: int = 20, owner_actor_id: int | None = None) -> list[Workflow]:
    query = select(Workflow).order_by(Workflow.created_at.desc()).limit(limit)
    if owner_actor_id is not None:
        query = query.where(Workflow.owner_actor_id == owner_actor_id)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        result = await session.scalars(query)
        return list(result)
