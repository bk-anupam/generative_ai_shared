from enum import StrEnum
from types import MappingProxyType
from typing import Annotated
from uuid import UUID

from pydantic import StringConstraints

from app.modules.campus.contracts import CampusLocationRef, DomainContract, Slug


class IssueCategory(StrEnum):
    FURNITURE_DAMAGE = "furniture-damage"
    MISSING_FURNITURE = "missing-furniture"
    ELECTRICAL = "electrical"
    WIFI_NETWORK = "wifi-network"
    PLUMBING_WATER = "plumbing-water"
    HOUSEKEEPING = "housekeeping"
    HOSTEL_MAINTENANCE = "hostel-maintenance"
    CLASSROOM_INFRASTRUCTURE = "classroom-infrastructure"
    LAB_EQUIPMENT = "lab-equipment"
    HVAC = "hvac"
    ACCESSIBILITY = "accessibility"
    DINING_SANITATION = "dining-sanitation"
    TRANSPORT = "transport"
    SECURITY = "security"
    OTHER = "other"


ISSUE_LABELS = MappingProxyType(
    {
        IssueCategory.FURNITURE_DAMAGE: "Furniture damage",
        IssueCategory.MISSING_FURNITURE: "Missing furniture",
        IssueCategory.ELECTRICAL: "Electrical fault",
        IssueCategory.WIFI_NETWORK: "Wi-Fi and network issue",
        IssueCategory.PLUMBING_WATER: "Plumbing and water issue",
        IssueCategory.HOUSEKEEPING: "Housekeeping",
        IssueCategory.HOSTEL_MAINTENANCE: "Hostel maintenance",
        IssueCategory.CLASSROOM_INFRASTRUCTURE: "Classroom infrastructure",
        IssueCategory.LAB_EQUIPMENT: "Laboratory equipment",
        IssueCategory.HVAC: "Air conditioning and ventilation",
        IssueCategory.ACCESSIBILITY: "Campus accessibility",
        IssueCategory.DINING_SANITATION: "Dining and sanitation",
        IssueCategory.TRANSPORT: "Transport",
        IssueCategory.SECURITY: "Campus security",
        IssueCategory.OTHER: "Other or unknown issue",
    }
)


class IssueSeverity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentReportInput(DomainContract):
    category: Slug
    location: CampusLocationRef
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)
    ]
    severity: IssueSeverity | None = None
    asset_id: UUID | None = None
    evidence_ids: tuple[UUID, ...] = ()
