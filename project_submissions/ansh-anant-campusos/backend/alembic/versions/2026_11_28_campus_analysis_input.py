"""Persist an input fingerprint for CampusOS perception."""

import sqlalchemy as sa
from alembic import op

revision = "campus_analysis_input_v1"
down_revision = "campus_approval_v1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "campus_agent_runs",
        sa.Column("input_hash", sa.String(64), nullable=True),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_column("campus_agent_runs", "input_hash")
