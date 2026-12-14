"""Persist recipient read state for CampusOS operational updates."""

import sqlalchemy as sa
from alembic import op

revision = "campus_notice_receipts"
down_revision = "campus_operations_v1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "campus_notice_receipts",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("event_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name=op.f(
            "fk_campus_notice_receipts_user_id_users"
        )),
        sa.ForeignKeyConstraint(["event_id"], ["campus_incident_events.id"], name=op.f(
            "fk_campus_notice_receipts_event_id_campus_incident_events"
        )),
        sa.PrimaryKeyConstraint("user_id", "event_id", name=op.f("pk_campus_notice_receipts")),
    )


def downgrade() -> None:
    op.drop_table("campus_notice_receipts")
