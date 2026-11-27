"""create tool_cache

Revision ID: 0001
Revises:
Create Date: 2026-10-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "tool_cache",
        sa.Column("key", sa.String(length=64), primary_key=True),
        sa.Column("tool_name", sa.String(length=64), nullable=False),
        sa.Column("arguments", sa.JSON(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_tool_cache_tool_name", "tool_cache", ["tool_name"])
    op.create_index("ix_tool_cache_expires_at", "tool_cache", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_tool_cache_expires_at", table_name="tool_cache")
    op.drop_index("ix_tool_cache_tool_name", table_name="tool_cache")
    op.drop_table("tool_cache")
