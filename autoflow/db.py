from datetime import datetime

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from autoflow.config import DATABASE_URL

engine = create_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))

# PostgresSaver requires autocommit and dict rows; prepare_threshold=0 avoids prepared-statement clashes across pooled connections.
pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
    DATABASE_URL,
    open=False,
    kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
)
checkpointer = PostgresSaver(pool)


class Base(DeclarativeBase):
    pass


class Workflow(Base):
    __tablename__ = "workflows"

    id: Mapped[str] = mapped_column(primary_key=True)
    request: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


def init_db() -> None:
    # One plain attempt first: a pool would retry in the background and flood the terminal with warnings.
    psycopg.connect(DATABASE_URL, connect_timeout=5).close()
    pool.open(wait=True, timeout=5)
    checkpointer.setup()
    Base.metadata.create_all(engine)


def add_workflow(workflow_id: str, request: str) -> None:
    with Session(engine) as session:
        session.add(Workflow(id=workflow_id, request=request))
        session.commit()


def list_workflows(limit: int = 20) -> list[Workflow]:
    with Session(engine) as session:
        return list(session.scalars(select(Workflow).order_by(Workflow.created_at.desc()).limit(limit)))
