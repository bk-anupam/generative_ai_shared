from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.common.models import TimestampMixin, UUIDPrimaryKeyMixin
from app.core.database import Base


class CampusSite(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_sites"

    name: Mapped[str] = mapped_column(String(160))
    is_demo: Mapped[bool]


class OperationsDepartment(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_departments"
    __table_args__ = (
        UniqueConstraint("campus_id", "id", name="uq_campus_department_scope_id"),
        UniqueConstraint("campus_id", "slug", name="uq_campus_department_scope_slug"),
    )

    campus_id: Mapped[UUID] = mapped_column(ForeignKey("campus_sites.id"))
    slug: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(160))
    active: Mapped[bool]


class CampusMembership(TimestampMixin, Base):
    __tablename__ = "campus_memberships"
    __table_args__ = (
        ForeignKeyConstraint(
            ["campus_id", "department_id"],
            ["campus_departments.campus_id", "campus_departments.id"],
        ),
        CheckConstraint("role IN ('student', 'staff', 'admin')", name="role_allowed"),
        CheckConstraint("(role = 'staff') = (department_id IS NOT NULL)", name="staff_department"),
        Index("ix_campus_memberships_user", "user_id"),
    )

    campus_id: Mapped[UUID] = mapped_column(ForeignKey("campus_sites.id"), primary_key=True)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), primary_key=True)
    department_id: Mapped[UUID | None]
    role: Mapped[str] = mapped_column(String(16))
    active: Mapped[bool]


class CampusPolicySnapshot(TimestampMixin, Base):
    __tablename__ = "campus_policy_snapshots"

    campus_id: Mapped[UUID] = mapped_column(ForeignKey("campus_sites.id"), primary_key=True)
    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    catalog: Mapped[dict] = mapped_column(JSONB)
    configuration: Mapped[dict] = mapped_column(JSONB)
    sequence: Mapped[int] = mapped_column(Integer)
    __table_args__ = (UniqueConstraint("campus_id", "sequence"),)


class CampusIncident(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_incidents"
    __table_args__ = (
        UniqueConstraint("campus_id", "id", name="uq_campus_incident_scope_id"),
        UniqueConstraint(
            "campus_id", "reporter_id", "request_id", name="uq_campus_incident_request"
        ),
        ForeignKeyConstraint(
            ["campus_id", "reporter_id"],
            ["campus_memberships.campus_id", "campus_memberships.user_id"],
        ),
        ForeignKeyConstraint(
            ["campus_id", "policy_version"],
            ["campus_policy_snapshots.campus_id", "campus_policy_snapshots.version"],
        ),
        CheckConstraint(
            "status IN ('triage', 'assigned', 'in_progress', "
            "'awaiting_verification', 'resolved', 'reopened', 'cancelled')",
            name="status_allowed",
        ),
        Index("ix_campus_incidents_scope_created", "campus_id", "created_at"),
    )

    campus_id: Mapped[UUID]
    reporter_id: Mapped[UUID]
    request_id: Mapped[UUID]
    payload_sha256: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    severity: Mapped[str | None] = mapped_column(String(16))
    location: Mapped[dict] = mapped_column(JSONB)
    location_label: Mapped[str] = mapped_column(Text)
    asset_id: Mapped[UUID | None]
    status: Mapped[str] = mapped_column(String(32))
    version: Mapped[int] = mapped_column(Integer, default=1)
    policy_version: Mapped[str] = mapped_column(String(64))
    routing_decision: Mapped[dict] = mapped_column(JSONB)
    approved_complaint: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class CampusWorkOrder(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_work_orders"
    __table_args__ = (
        UniqueConstraint("campus_id", "incident_id"),
        ForeignKeyConstraint(
            ["campus_id", "incident_id"], ["campus_incidents.campus_id", "campus_incidents.id"]
        ),
        ForeignKeyConstraint(
            ["campus_id", "department_id"],
            ["campus_departments.campus_id", "campus_departments.id"],
        ),
        CheckConstraint(
            "status IN ('assigned', 'acknowledged', 'in_progress', "
            "'completion_proposed', 'verified', 'reopened', 'cancelled')",
            name="status_allowed",
        ),
        Index("ix_campus_work_orders_scope_queue", "campus_id", "department_id"),
    )

    campus_id: Mapped[UUID]
    incident_id: Mapped[UUID]
    department_id: Mapped[UUID]
    status: Mapped[str] = mapped_column(String(32))


class CampusIncidentEvent(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_incident_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["campus_id", "incident_id"], ["campus_incidents.campus_id", "campus_incidents.id"]
        ),
        ForeignKeyConstraint(
            ["campus_id", "actor_id"],
            ["campus_memberships.campus_id", "campus_memberships.user_id"],
        ),
        UniqueConstraint("campus_id", "incident_id", "version"),
    )

    campus_id: Mapped[UUID]
    incident_id: Mapped[UUID]
    actor_id: Mapped[UUID]
    version: Mapped[int]
    action: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(32))
    note: Mapped[str | None] = mapped_column(Text)


class CampusIncidentEvidence(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_incident_evidence"
    __table_args__ = (
        ForeignKeyConstraint(
            ["campus_id", "incident_id"], ["campus_incidents.campus_id", "campus_incidents.id"]
        ),
        ForeignKeyConstraint(
            ["campus_id", "uploader_id"],
            ["campus_memberships.campus_id", "campus_memberships.user_id"],
        ),
        UniqueConstraint("campus_id", "incident_id", "kind", "checksum"),
        CheckConstraint("kind IN ('report', 'completion')", name="kind_allowed"),
    )

    campus_id: Mapped[UUID]
    incident_id: Mapped[UUID]
    uploader_id: Mapped[UUID]
    kind: Mapped[str] = mapped_column(String(16))
    storage_key: Mapped[str] = mapped_column(String(255), unique=True)
    mime_type: Mapped[str] = mapped_column(String(50))
    checksum: Mapped[str] = mapped_column(String(64))


class CampusNoticeReceipt(Base):
    __tablename__ = "campus_notice_receipts"

    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), primary_key=True)
    event_id: Mapped[UUID] = mapped_column(
        ForeignKey("campus_incident_events.id"), primary_key=True
    )


class CampusAgentRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_agent_runs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["campus_id", "actor_id"],
            ["campus_memberships.campus_id", "campus_memberships.user_id"],
        ),
        CheckConstraint("status IN ('running', 'succeeded', 'failed')", name="status_allowed"),
        Index("ix_campus_agent_runs_scope_created", "campus_id", "created_at"),
    )

    campus_id: Mapped[UUID]
    actor_id: Mapped[UUID]
    task: Mapped[str] = mapped_column(String(64))
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(160))
    status: Mapped[str] = mapped_column(String(16))
    input_hash: Mapped[str | None] = mapped_column(String(64))
    used_image: Mapped[bool]
    result: Mapped[dict | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(64))


class CampusReportDraft(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_report_drafts"
    __table_args__ = (
        UniqueConstraint("campus_id", "reporter_id"),
        ForeignKeyConstraint(
            ["campus_id", "reporter_id"],
            ["campus_memberships.campus_id", "campus_memberships.user_id"],
        ),
    )

    campus_id: Mapped[UUID]
    reporter_id: Mapped[UUID]
    state: Mapped[dict] = mapped_column(JSONB)
    images: Mapped[list[bytes]] = mapped_column(ARRAY(LargeBinary))


class CampusKnowledgeDocument(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "campus_knowledge_documents"
    __table_args__ = (UniqueConstraint("campus_id", "title", "version"),)

    campus_id: Mapped[UUID] = mapped_column(ForeignKey("campus_sites.id"))
    publisher_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    title: Mapped[str] = mapped_column(String(160))
    version: Mapped[int]
    body: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(String(2048))
    active: Mapped[bool]
