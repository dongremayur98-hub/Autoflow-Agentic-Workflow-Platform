"""actors: people and API keys, workflow owner

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-17
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "actors",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False, unique=True),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("key_hash", sa.Text(), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.add_column("workflows", sa.Column("owner_actor_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "workflows_owner_actor_id_fkey", "workflows", "actors", ["owner_actor_id"], ["id"], ondelete="SET NULL"
    )


def downgrade() -> None:
    op.drop_constraint("workflows_owner_actor_id_fkey", "workflows", type_="foreignkey")
    op.drop_column("workflows", "owner_actor_id")
    op.drop_table("actors")
