"""Record CampusOS perception executions and outcomes."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "campus_agent_runs_v1"
down_revision = "campus_notice_receipts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "campus_agent_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("campus_id", sa.Uuid(), nullable=False),
        sa.Column("actor_id", sa.Uuid(), nullable=False),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("model", sa.String(160), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("used_image", sa.Boolean(), nullable=False),
        sa.Column("result", JSONB(), nullable=True),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_campus_agent_runs")),
        sa.ForeignKeyConstraint(
            ["campus_id", "actor_id"], ["campus_memberships.campus_id", "campus_memberships.user_id"],
            name=op.f("fk_campus_agent_runs_campus_id_campus_memberships"),
        ),
        sa.CheckConstraint(
            "status IN ('running', 'succeeded', 'failed')",
            name=op.f("ck_campus_agent_runs_status_allowed"),
        ),
    )
    op.create_index("ix_campus_agent_runs_scope_created", "campus_agent_runs", ["campus_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_campus_agent_runs_scope_created", table_name="campus_agent_runs")
    op.drop_table("campus_agent_runs")
