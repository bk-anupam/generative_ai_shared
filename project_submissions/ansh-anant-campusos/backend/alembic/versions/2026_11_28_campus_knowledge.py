"""Version campus knowledge documents."""

import sqlalchemy as sa
from alembic import op

revision = "campus_knowledge_v1"
down_revision = "campus_report_drafts_v1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "campus_knowledge_documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("campus_id", sa.Uuid(), nullable=False),
        sa.Column("publisher_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(160), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("source_url", sa.String(2048), nullable=True),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_campus_knowledge_documents")),
        sa.ForeignKeyConstraint(
            ["campus_id"],
            ["campus_sites.id"],
            name=op.f("fk_campus_knowledge_documents_campus_id_campus_sites"),
        ),
        sa.ForeignKeyConstraint(
            ["publisher_id"],
            ["users.id"],
            name=op.f("fk_campus_knowledge_documents_publisher_id_users"),
        ),
        sa.UniqueConstraint(
            "campus_id", "title", "version", name=op.f("uq_campus_knowledge_documents_campus_id")
        ),
    )


def downgrade() -> None:
    op.drop_table("campus_knowledge_documents")
