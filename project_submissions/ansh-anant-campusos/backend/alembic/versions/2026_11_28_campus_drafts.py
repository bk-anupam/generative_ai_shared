"""Add private CampusOS report drafts."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

revision = "campus_report_drafts_v1"
down_revision = "campus_analysis_input_v1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "campus_report_drafts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("campus_id", sa.Uuid(), nullable=False),
        sa.Column("reporter_id", sa.Uuid(), nullable=False),
        sa.Column("state", JSONB(), nullable=False),
        sa.Column("images", ARRAY(sa.LargeBinary()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_campus_report_drafts")),
        sa.UniqueConstraint(
            "campus_id", "reporter_id", name=op.f("uq_campus_report_drafts_campus_id")
        ),
        sa.ForeignKeyConstraint(
            ["campus_id", "reporter_id"],
            ["campus_memberships.campus_id", "campus_memberships.user_id"],
            name=op.f("fk_campus_report_drafts_campus_id_campus_memberships"),
        ),
    )


def downgrade() -> None:
    op.drop_table("campus_report_drafts")
