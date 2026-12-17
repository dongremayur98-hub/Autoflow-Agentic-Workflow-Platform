"""workflow lifecycle columns, timestamptz

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-18
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

TZ = sa.DateTime(timezone=True)
# Naive values were written by now() in the server's zone; this reads them back in that zone.
TZ_NAME = "current_setting('TimeZone')"


def upgrade() -> None:
    op.add_column("workflows", sa.Column("status", sa.Text(), server_default="queued", nullable=False))
    op.add_column("workflows", sa.Column("resume_value", sa.Text(), nullable=True))
    op.add_column("workflows", sa.Column("idempotency_key", sa.Text(), nullable=True))
    op.add_column("workflows", sa.Column("error_code", sa.Text(), nullable=True))
    op.add_column("workflows", sa.Column("lease_owner", sa.Text(), nullable=True))
    op.add_column("workflows", sa.Column("lease_expires_at", TZ, nullable=True))
    op.add_column("workflows", sa.Column("run_attempt", sa.Integer(), server_default="0", nullable=False))
    op.add_column("workflows", sa.Column("updated_at", TZ, server_default=sa.func.now(), nullable=False))
    # The default only covers new rows; workflows that already exist have no lease and unfinished work is resumable.
    op.execute("UPDATE workflows SET status = 'stopped'")
    op.create_unique_constraint(
        "uq_workflows_owner_idempotency_key", "workflows", ["owner_actor_id", "idempotency_key"]
    )
    op.create_index("ix_workflows_status_lease_expires_at", "workflows", ["status", "lease_expires_at"])
    op.alter_column("workflows", "created_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        postgresql_using="created_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("actors", "created_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        postgresql_using="created_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("tool_executions", "started_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        postgresql_using="started_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("tool_executions", "finished_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=True,
        postgresql_using="finished_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("audit_events", "ts", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        postgresql_using="ts AT TIME ZONE " + TZ_NAME)
    op.alter_column("approvals", "requested_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        postgresql_using="requested_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("approvals", "expires_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        postgresql_using="expires_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("approvals", "decided_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=True,
        postgresql_using="decided_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("workflows", "created_at", type_=TZ, existing_type=sa.DateTime(), existing_nullable=False,
        server_default=sa.func.now(), postgresql_using="created_at AT TIME ZONE " + TZ_NAME)


def downgrade() -> None:
    op.alter_column("workflows", "created_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        postgresql_using="created_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("actors", "created_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        postgresql_using="created_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("tool_executions", "started_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        postgresql_using="started_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("tool_executions", "finished_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=True,
        postgresql_using="finished_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("audit_events", "ts", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        postgresql_using="ts AT TIME ZONE " + TZ_NAME)
    op.alter_column("approvals", "requested_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        postgresql_using="requested_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("approvals", "expires_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        postgresql_using="expires_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("approvals", "decided_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=True,
        postgresql_using="decided_at AT TIME ZONE " + TZ_NAME)
    op.alter_column("workflows", "created_at", type_=sa.DateTime(), existing_type=TZ, existing_nullable=False,
        server_default=sa.func.now(), postgresql_using="created_at AT TIME ZONE " + TZ_NAME)
    op.drop_index("ix_workflows_status_lease_expires_at", table_name="workflows")
    op.drop_constraint("uq_workflows_owner_idempotency_key", "workflows", type_="unique")
    for column in [
        "updated_at", "run_attempt", "lease_expires_at", "lease_owner",
        "error_code", "idempotency_key", "resume_value", "status",
    ]:
        op.drop_column("workflows", column)
