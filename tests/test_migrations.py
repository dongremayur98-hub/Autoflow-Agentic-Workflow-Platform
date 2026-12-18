from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from tests.helpers import alembic_config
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
    command.upgrade(alembic_config(ALEMBIC_INI), "head")
    with sync_engine.connect() as conn:
        context = MigrationContext.configure(conn, opts={"include_object": include_in_migrations})
        assert compare_metadata(context, Base.metadata) == []


def test_downgrade_one_step_and_back():
    config = alembic_config(ALEMBIC_INI)
    command.upgrade(config, "head")
    try:
        command.downgrade(config, "-1")
    finally:
        command.upgrade(config, "head")


def test_baseline_adopts_an_existing_workflows_table(sync_engine):
    config = alembic_config(ALEMBIC_INI)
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


LIFECYCLE_COLUMNS = {
    "status", "resume_value", "idempotency_key", "error_code",
    "lease_owner", "lease_expires_at", "run_attempt", "updated_at",
}
TIMESTAMP_COLUMNS = [
    ("workflows", "created_at"),
    ("workflows", "lease_expires_at"),
    ("workflows", "updated_at"),
    ("actors", "created_at"),
    ("tool_executions", "started_at"),
    ("tool_executions", "finished_at"),
    ("audit_events", "ts"),
    ("approvals", "requested_at"),
    ("approvals", "expires_at"),
    ("approvals", "decided_at"),
]


def test_workflow_lifecycle_columns_exist(sync_engine):
    command.upgrade(alembic_config(ALEMBIC_INI), "head")
    with sync_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT column_name, is_nullable, column_default FROM information_schema.columns "
                "WHERE table_name = 'workflows'"
            )
        ).all()
    columns = {name: (nullable, default) for name, nullable, default in rows}
    assert LIFECYCLE_COLUMNS <= set(columns)
    assert columns["status"][0] == "NO" and "queued" in columns["status"][1]
    assert columns["run_attempt"][0] == "NO" and columns["run_attempt"][1] == "0"


def test_timestamps_are_timezone_aware(sync_engine):
    command.upgrade(alembic_config(ALEMBIC_INI), "head")
    with sync_engine.connect() as conn:
        for table, column in TIMESTAMP_COLUMNS:
            data_type = conn.execute(
                text("SELECT data_type FROM information_schema.columns WHERE table_name = :t AND column_name = :c"),
                {"t": table, "c": column},
            ).scalar()
            assert data_type == "timestamp with time zone", (table, column)


def test_existing_workflows_are_backfilled_stopped(sync_engine):
    config = alembic_config(ALEMBIC_INI)
    command.upgrade(config, "head")
    try:
        command.downgrade(config, "0005")
        with sync_engine.begin() as conn:
            conn.execute(text("INSERT INTO workflows (id, request) VALUES ('mig-old', 'x')"))
        command.upgrade(config, "head")
        with sync_engine.begin() as conn:
            conn.execute(text("INSERT INTO workflows (id, request) VALUES ('mig-new', 'y')"))
            old = conn.execute(text("SELECT status FROM workflows WHERE id = 'mig-old'")).scalar()
            new = conn.execute(text("SELECT status FROM workflows WHERE id = 'mig-new'")).scalar()
        assert old == "stopped"
        assert new == "queued"
    finally:
        command.upgrade(config, "head")
        with sync_engine.begin() as conn:
            conn.execute(text("DELETE FROM workflows WHERE id IN ('mig-old', 'mig-new')"))


def test_existing_audit_and_approval_rows_survive_the_conversion(sync_engine):
    config = alembic_config(ALEMBIC_INI)
    command.upgrade(config, "head")
    try:
        command.downgrade(config, "0005")
        with sync_engine.begin() as conn:
            conn.execute(text("INSERT INTO audit_events (kind) VALUES ('mig_test')"))
            conn.execute(text("INSERT INTO workflows (id, request) VALUES ('mig-w', 'x')"))
            conn.execute(
                text(
                    "INSERT INTO approvals (id, workflow_id, kind, payload, payload_hash, status, expires_at) "
                    "VALUES ('mig-a', 'mig-w', 'plan', '{}', 'h', 'pending', now())"
                )
            )
        command.upgrade(config, "head")
        command.downgrade(config, "0005")
        command.upgrade(config, "head")
        with sync_engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM audit_events WHERE kind = 'mig_test'")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM approvals WHERE id = 'mig-a'")).scalar() == 1
    finally:
        command.upgrade(config, "head")
        with sync_engine.begin() as conn:
            conn.execute(text("TRUNCATE audit_events"))
            conn.execute(text("DELETE FROM approvals WHERE id = 'mig-a'"))
            conn.execute(text("DELETE FROM workflows WHERE id = 'mig-w'"))


def test_upgrade_from_an_empty_schema(sync_engine):
    config = alembic_config(ALEMBIC_INI)
    command.upgrade(config, "head")
    try:
        command.downgrade(config, "base")
        command.upgrade(config, "head")
        with sync_engine.connect() as conn:
            for table in ["workflows", "tool_executions", "audit_events", "actors", "approvals"]:
                assert conn.execute(text("SELECT to_regclass(:t)"), {"t": table}).scalar() == table
    finally:
        command.upgrade(config, "head")


def test_timestamp_values_keep_their_wall_clock_through_the_conversion(sync_engine):
    config = alembic_config(ALEMBIC_INI)
    wall = "2026-01-02 03:04:05"
    probes = [("approvals", "expires_at"), ("audit_events", "ts"), ("workflows", "created_at")]

    def read(conn, as_local):
        out = []
        for table, column in probes:
            expr = f"{column} AT TIME ZONE current_setting('TimeZone')" if as_local else column
            where = {"approvals": "id = 'mig-ts'", "audit_events": "kind = 'mig_ts'", "workflows": "id = 'mig-ts'"}[table]
            out.append(str(conn.execute(text(f"SELECT {expr} FROM {table} WHERE {where}")).scalar()))
        return out

    command.upgrade(config, "head")
    try:
        command.downgrade(config, "0005")
        with sync_engine.begin() as conn:
            conn.execute(text(f"INSERT INTO workflows (id, request, created_at) VALUES ('mig-ts', 'x', '{wall}')"))
            conn.execute(text(f"INSERT INTO audit_events (kind, ts) VALUES ('mig_ts', '{wall}')"))
            conn.execute(
                text(
                    "INSERT INTO approvals (id, workflow_id, kind, payload, payload_hash, status, expires_at) "
                    f"VALUES ('mig-ts', 'mig-ts', 'plan', '{{}}', 'h', 'pending', '{wall}')"
                )
            )
        command.upgrade(config, "head")
        with sync_engine.connect() as conn:
            assert read(conn, as_local=True) == [wall] * 3
        command.downgrade(config, "0005")
        with sync_engine.connect() as conn:
            assert read(conn, as_local=False) == [wall] * 3
    finally:
        command.upgrade(config, "head")
        with sync_engine.begin() as conn:
            conn.execute(text("TRUNCATE audit_events"))
            conn.execute(text("DELETE FROM approvals WHERE id = 'mig-ts'"))
            conn.execute(text("DELETE FROM workflows WHERE id = 'mig-ts'"))


def test_migrations_leave_root_handlers_alone():
    import logging

    root = logging.getLogger()
    sentinel = logging.NullHandler()
    root.addHandler(sentinel)
    try:
        command.upgrade(alembic_config(ALEMBIC_INI), "head")
        assert sentinel in root.handlers
    finally:
        root.removeHandler(sentinel)
