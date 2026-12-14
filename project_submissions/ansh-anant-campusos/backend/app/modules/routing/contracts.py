from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import StrictInt, model_validator

from app.modules.campus.catalog import LocationIssue
from app.modules.campus.contracts import CampusDepartment, CampusLocationRef, DomainContract, Slug


class RoutingPolicy(DomainContract):
    id: UUID
    department_id: UUID
    category: Slug
    scope: CampusLocationRef
    asset_kind: Slug | None = None
    priority: StrictInt = 0
    active: bool = True


class RoutingConfiguration(DomainContract):
    version: Slug
    departments: tuple[CampusDepartment, ...] = ()
    policies: tuple[RoutingPolicy, ...] = ()

    @model_validator(mode="after")
    def validate_identifiers(self) -> Self:
        if len({item.id for item in self.departments}) != len(self.departments):
            raise ValueError("Duplicate department ID.")
        if len({(item.campus_id, item.slug) for item in self.departments}) != len(self.departments):
            raise ValueError("Duplicate department slug within a campus.")
        if len({item.id for item in self.policies}) != len(self.policies):
            raise ValueError("Duplicate routing policy ID.")
        return self


class RoutingOutcome(StrEnum):
    MATCHED = "MATCHED"
    AMBIGUOUS = "AMBIGUOUS"
    NO_MATCH = "NO_MATCH"
    INVALID_INPUT = "INVALID_INPUT"


class RoutingConfidence(StrEnum):
    UNIQUE_BEST = "UNIQUE_BEST"
    TIED_BEST = "TIED_BEST"
    NONE = "NONE"


class RoutingReason(StrEnum):
    UNIQUE_BEST_POLICY = "UNIQUE_BEST_POLICY"
    TIED_BEST_POLICIES = "TIED_BEST_POLICIES"
    NO_ELIGIBLE_POLICY = "NO_ELIGIBLE_POLICY"
    UNCLASSIFIED_ISSUE = "UNCLASSIFIED_ISSUE"
    TRIAGE_QUEUE_AVAILABLE = "TRIAGE_QUEUE_AVAILABLE"
    TRIAGE_QUEUE_TIED = "TRIAGE_QUEUE_TIED"
    TRIAGE_QUEUE_UNAVAILABLE = "TRIAGE_QUEUE_UNAVAILABLE"


class RoutingDecision(DomainContract):
    outcome: RoutingOutcome
    recommended_department: CampusDepartment | None = None
    eligible_departments: tuple[CampusDepartment, ...] = ()
    triage_department: CampusDepartment | None = None
    reason_codes: tuple[RoutingReason | LocationIssue, ...]
    explanations: tuple[str, ...]
    policy_version: Slug
    winning_policy_ids: tuple[UUID, ...] = ()
    confidence: RoutingConfidence
    requires_manual_triage: bool
