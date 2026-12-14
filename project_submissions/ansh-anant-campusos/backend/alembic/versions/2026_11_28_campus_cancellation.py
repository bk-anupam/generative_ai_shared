"""Allow cancelled campus incidents and work orders."""

from alembic import op

revision = "campus_cancellation_v1"
down_revision = "campus_knowledge_v1"
branch_labels = None
depends_on = None

STATES = {
    "campus_incidents": "'triage', 'assigned', 'in_progress', 'awaiting_verification', 'resolved', 'reopened'",
    "campus_work_orders": "'assigned', 'acknowledged', 'in_progress', 'completion_proposed', 'verified', 'reopened'",
}


def _change(include_cancelled: bool) -> None:
    for table, values in STATES.items():
        name = op.f(f"ck_{table}_status_allowed")
        op.drop_constraint(name, table, type_="check")
        statuses = f"{values}, 'cancelled'" if include_cancelled else values
        op.create_check_constraint(name, table, f"status IN ({statuses})")


def upgrade() -> None:
    _change(True)


def downgrade() -> None:
    # PostgreSQL refuses the old constraint if cancellation records still exist.
    _change(False)
