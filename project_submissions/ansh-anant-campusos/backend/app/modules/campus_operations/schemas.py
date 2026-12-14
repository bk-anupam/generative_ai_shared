from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StrictInt, StringConstraints

from app.modules.campus.contracts import DomainContract
from app.modules.incidents.contracts import IncidentReportInput


class Role(StrEnum):
    STUDENT = "student"
    STAFF = "staff"
    ADMIN = "admin"


class Action(StrEnum):
    ASSIGN = "assign"
    ACKNOWLEDGE = "acknowledge"
    START = "start"
    PROPOSE_COMPLETION = "propose_completion"
    VERIFY = "verify"
    DISPUTE = "dispute"
    REQUEST_CLARIFICATION = "request_clarification"
    RESPOND_CLARIFICATION = "respond_clarification"
    CANCEL = "cancel"


class ApprovedComplaint(DomainContract):
    subject: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=200)]
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=10000)]
    policy_version: str
    department_id: UUID | None
    evidence_sha256: tuple[Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")], ...] = ()


class SubmitIncident(IncidentReportInput):
    request_id: UUID
    approved_complaint: ApprovedComplaint | None = None


class TransitionCommand(DomainContract):
    action: Action
    version: Annotated[StrictInt, Field(ge=1)]
    department_id: UUID | None = None
    note: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
        | None
    ) = None


class CampusAccess(DomainContract):
    campus_id: UUID
    campus_name: str
    role: Role
    is_demo: bool
    department_name: str | None = None


class DepartmentOption(DomainContract):
    id: UUID
    name: str


class LocationOption(DomainContract):
    path: tuple[UUID, ...]
    label: str


class CatalogRead(DomainContract):
    locations: tuple[LocationOption, ...]
    categories: dict[str, str]
    departments: tuple[DepartmentOption, ...]


class IncidentRead(DomainContract):
    id: UUID
    category: str
    description: str
    location_label: str
    status: str
    version: int
    policy_version: str
    routing_outcome: str
    winning_policy_ids: tuple[UUID, ...]
    department_id: UUID | None
    department_name: str | None
    work_status: str | None
    created_at: datetime
    approved_complaint: ApprovedComplaint | None = None


class EventRead(DomainContract):
    version: int
    action: str
    status: str
    note: str | None
    created_at: datetime


class EvidenceRead(DomainContract):
    id: UUID
    kind: str
    created_at: datetime


class NoticeRead(DomainContract):
    id: UUID
    incident_id: UUID
    action: str
    status: str
    created_at: datetime
    is_read: bool


class RecurringIssue(DomainContract):
    category: str
    building: str
    reports: int
    open_reports: int


class ExplorerRead(DomainContract):
    location_label: str
    categories: dict[str, int]
    statuses: dict[str, int]
    recurring_issues: list[RecurringIssue] = []


class IncidentSearchHit(DomainContract):
    id: UUID
    category: str
    location_label: str
    status: str


class ReviewInsights(DomainContract):
    priority: str
    related_building_reports: int | None
    possible_duplicates: list[IncidentSearchHit] = Field(default_factory=list)


class DirectoryHit(DomainContract):
    kind: Literal["asset", "department", "guidance"]
    id: UUID
    title: str
    detail: str


class AssetHistory(DomainContract):
    id: UUID
    name: str
    kind: str
    location: str
    reports: list[IncidentSearchHit]
