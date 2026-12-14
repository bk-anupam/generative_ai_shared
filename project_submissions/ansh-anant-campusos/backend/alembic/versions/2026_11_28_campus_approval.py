"""Store the explicitly approved CampusOS complaint."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "campus_approval_v1"
down_revision = "campus_agent_runs_v1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("campus_incidents", sa.Column("approved_complaint", JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("campus_incidents", "approved_complaint")
