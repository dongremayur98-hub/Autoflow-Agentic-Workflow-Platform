from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, text

from autoflow.config import DATABASE_URL
from autoflow.models import Base, include_in_migrations

ALEMBIC_INI = Path(__file__).resolve().parent.parent / "alembic.ini"


@pytest.fixture
def sync_engine():
    engine = create_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))
    yield engine
    engine.dispose()


def test_models_and_migrations_agree(sync_engine):
    command.upgrade(Config(ALEMBIC_INI), "head")
    with sync_engine.connect() as conn:
        context = MigrationContext.configure(conn, opts={"include_object": include_in_migrations})
        assert compare_metadata(context, Base.metadata) == []


def test_downgrade_one_step_and_back():
    config = Config(ALEMBIC_INI)
    command.upgrade(config, "head")
    try:
        command.downgrade(config, "-1")
    finally:
        command.upgrade(config, "head")


def test_baseline_adopts_an_existing_workflows_table(sync_engine):
    config = Config(ALEMBIC_INI)
    command.upgrade(config, "head")
    try:
        command.downgrade(config, "base")
        # What create_all left behind before Alembic: the table, no alembic_version.
        with sync_engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE workflows (id VARCHAR PRIMARY KEY, request TEXT NOT NULL, "
                    "created_at TIMESTAMP NOT NULL DEFAULT now())"
                )
            )
            conn.execute(text("INSERT INTO workflows (id, request) VALUES ('old', 'kept')"))
        command.upgrade(config, "head")
        with sync_engine.connect() as conn:
            assert conn.execute(text("SELECT request FROM workflows WHERE id = 'old'")).scalar() == "kept"
    finally:
        command.upgrade(config, "head")
        with sync_engine.begin() as conn:
            conn.execute(text("DELETE FROM workflows WHERE id = 'old'"))
