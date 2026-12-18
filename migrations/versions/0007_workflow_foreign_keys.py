"""foreign keys from tool_executions and approvals to workflows

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-18
"""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Fails if orphan rows exist; delete them first. audit_events has no FK so the trail outlives a deleted workflow.
    for table in ("tool_executions", "approvals"):
        op.create_foreign_key(f"{table}_workflow_id_fkey", table, "workflows", ["workflow_id"], ["id"], ondelete="CASCADE")


def downgrade() -> None:
    for table in ("tool_executions", "approvals"):
        op.drop_constraint(f"{table}_workflow_id_fkey", table, type_="foreignkey")
