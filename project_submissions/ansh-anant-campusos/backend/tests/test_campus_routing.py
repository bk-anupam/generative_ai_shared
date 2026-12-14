from uuid import UUID

import pytest
from pydantic import ValidationError

from app.modules.campus.catalog import CampusCatalog, LocationIssue
from app.modules.campus.contracts import CampusDepartment, CampusLocationRef
from app.modules.incidents.contracts import ISSUE_LABELS, IncidentReportInput, IssueSeverity
from app.modules.incidents.contracts import IssueCategory as Issue
from app.modules.routing.contracts import (
    RoutingConfidence,
    RoutingConfiguration,
    RoutingOutcome,
    RoutingPolicy,
    RoutingReason,
)
from app.modules.routing.service import route_report
from scripts.campus_demo_data import (
    ACADEMIC,
    ACADEMIC_LOCATION,
    CATALOG,
    CHAIR,
    HOSTEL,
    HOSTEL_FLOOR,
    HOSTEL_LOCATION,
    HOSTEL_ROOM,
    LAB,
    NORTH,
    ROUTING,
    SOUTH,
    demo_id,
)


def _report(
    category: str = Issue.FURNITURE_DAMAGE,
    location: CampusLocationRef = HOSTEL_LOCATION,
    asset_id: UUID | None = None,
) -> IncidentReportInput:
    return IncidentReportInput(
        category=category,
        location=location,
        description="The reported item needs attention.",
        asset_id=asset_id,
    )


def _department(slug: str, campus_id: UUID = NORTH.id) -> CampusDepartment:
    return next(
        item for item in ROUTING.departments if item.slug == slug and item.campus_id == campus_id
    )


def _rule(department: CampusDepartment, **updates: object) -> RoutingPolicy:
    values = dict(
        id=demo_id(f"{department.id}/test-policy"),
        department_id=department.id,
        category=Issue.FURNITURE_DAMAGE,
        scope=CampusLocationRef(campus_id=NORTH.id),
    )
    return RoutingPolicy.model_validate(values | updates)


@pytest.mark.parametrize(
    ("category", "location", "asset_id", "expected"),
    [
        (Issue.FURNITURE_DAMAGE, HOSTEL_LOCATION, CHAIR.id, "facilities"),
        (Issue.MISSING_FURNITURE, HOSTEL_LOCATION, None, "hostel"),
        (Issue.WIFI_NETWORK, ACADEMIC_LOCATION, None, "it"),
    ],
)
def test_core_demo_scenarios(category, location, asset_id, expected):
    report = _report(category, location, asset_id)
    assert not report.evidence_ids
    result = route_report(report, CATALOG, ROUTING)
    assert result.outcome == RoutingOutcome.MATCHED
    assert result.recommended_department == _department(expected)
    assert result.policy_version == "demo-v1"
    assert result.confidence == RoutingConfidence.UNIQUE_BEST
    assert result.reason_codes == (RoutingReason.UNIQUE_BEST_POLICY,)
    assert not result.requires_manual_triage


def test_equal_ranks_require_manual_triage_and_order_is_stable():
    facilities = _department("facilities")
    hostel = _department("hostel").model_copy(
        update={"responsibilities": frozenset({Issue.FURNITURE_DAMAGE})}
    )
    config = RoutingConfiguration(
        version="test-v1",
        departments=(hostel, _department("triage"), facilities),
        policies=(_rule(hostel), _rule(facilities)),
    )
    report = _report()
    result = route_report(report, CATALOG, config)
    reversed_config = RoutingConfiguration(
        version=config.version,
        departments=config.departments[::-1],
        policies=config.policies[::-1],
    )
    assert result == route_report(report, CATALOG, config)
    assert result == route_report(report, CATALOG, reversed_config)
    assert result.outcome == RoutingOutcome.AMBIGUOUS
    assert result.confidence == RoutingConfidence.TIED_BEST
    assert result.recommended_department is None
    assert result.eligible_departments == (facilities, hostel)
    assert result.triage_department == _department("triage")
    assert result.requires_manual_triage


@pytest.mark.parametrize("category", [Issue.OTHER, "new-unconfigured-category"])
def test_unknown_issues_go_to_configured_campus_triage(category):
    result = route_report(_report(category), CATALOG, ROUTING)
    assert result.outcome == RoutingOutcome.NO_MATCH
    assert result.recommended_department is None
    assert result.triage_department == _department("triage")
    assert result.requires_manual_triage


def test_no_cross_campus_and_no_inactive_recommendation():
    local = _department("it").model_copy(update={"active": False})
    foreign = _department("it", SOUTH.id)
    config = RoutingConfiguration(
        version="test-v1",
        departments=(local, foreign, _department("triage", SOUTH.id)),
        policies=tuple(_rule(item, category=Issue.WIFI_NETWORK) for item in (local, foreign)),
    )
    result = route_report(_report(Issue.WIFI_NETWORK, ACADEMIC_LOCATION), CATALOG, config)
    assert result.outcome == RoutingOutcome.NO_MATCH
    assert result.eligible_departments == ()
    assert result.triage_department is None
    assert result.reason_codes[-1] == RoutingReason.TRIAGE_QUEUE_UNAVAILABLE


@pytest.mark.parametrize(
    ("location", "issue"),
    [
        (
            CampusLocationRef(campus_id=NORTH.id, building_id=LAB.id),
            LocationIssue.CROSS_CAMPUS_LOCATION,
        ),
        (
            CampusLocationRef(
                campus_id=NORTH.id,
                building_id=ACADEMIC.id,
                floor_id=HOSTEL_FLOOR.id,
                room_id=HOSTEL_ROOM.id,
            ),
            LocationIssue.INVALID_HIERARCHY,
        ),
        (
            CampusLocationRef(
                campus_id=NORTH.id,
                building_id=HOSTEL.id,
                floor_id=HOSTEL_FLOOR.id,
                room_id=demo_id("unknown-room"),
            ),
            LocationIssue.UNKNOWN_LOCATION,
        ),
    ],
)
def test_invalid_location_reports_reason(location, issue):
    result = route_report(_report(location=location), CATALOG, ROUTING)
    assert result.outcome == RoutingOutcome.INVALID_INPUT
    assert result.reason_codes == (issue,)
    assert not result.eligible_departments
    assert result.triage_department is None


def test_inactive_ancestor_invalidates_room_report():
    inactive = HOSTEL.model_copy(update={"active": False})
    catalog = CATALOG.model_copy(
        update={"buildings": (inactive, *(item for item in CATALOG.buildings if item != HOSTEL))}
    )
    assert route_report(_report(), catalog, ROUTING).reason_codes == (
        LocationIssue.INACTIVE_LOCATION,
    )


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_accepts_each_location_depth(depth):
    location = CampusLocationRef.model_validate(
        dict(
            zip(
                ("campus_id", "building_id", "floor_id", "room_id"),
                HOSTEL_LOCATION.path[:depth],
                strict=False,
            )
        )
    )
    assert (
        route_report(_report(location=location), CATALOG, ROUTING).outcome == RoutingOutcome.MATCHED
    )


@pytest.mark.parametrize(
    ("asset_id", "location", "issue"),
    [
        (demo_id("absent"), HOSTEL_LOCATION, LocationIssue.UNKNOWN_ASSET),
        (CHAIR.id, ACADEMIC_LOCATION, LocationIssue.ASSET_LOCATION_MISMATCH),
        (CHAIR.id, CampusLocationRef(campus_id=SOUTH.id), LocationIssue.ASSET_LOCATION_MISMATCH),
    ],
)
def test_invalid_assets_fail_closed(asset_id, location, issue):
    assert route_report(
        _report(location=location, asset_id=asset_id), CATALOG, ROUTING
    ).reason_codes == (issue,)


def test_empty_catalog_and_empty_config():
    assert route_report(_report(), CampusCatalog(), ROUTING).outcome == RoutingOutcome.INVALID_INPUT
    result = route_report(_report(), CATALOG, RoutingConfiguration(version="empty-v1"))
    assert result.outcome == RoutingOutcome.NO_MATCH
    assert result.reason_codes == (
        RoutingReason.NO_ELIGIBLE_POLICY,
        RoutingReason.TRIAGE_QUEUE_UNAVAILABLE,
    )


def test_department_responsibility_alone_cannot_route():
    config = RoutingConfiguration(version="test-v1", departments=(_department("facilities"),))
    assert route_report(_report(), CATALOG, config).outcome == RoutingOutcome.NO_MATCH


def test_specific_location_wins_before_priority():
    facilities = _department("facilities")
    hostel = _department("hostel").model_copy(
        update={"responsibilities": frozenset({Issue.FURNITURE_DAMAGE})}
    )
    config = RoutingConfiguration(
        version="test-v1",
        departments=(hostel, facilities),
        policies=(_rule(facilities, priority=999), _rule(hostel, scope=HOSTEL_LOCATION)),
    )
    result = route_report(_report(), CATALOG, config)
    assert result.recommended_department == hostel
    assert result.eligible_departments == (hostel, facilities)
    campus_report = _report(location=CampusLocationRef(campus_id=NORTH.id))
    assert route_report(campus_report, CATALOG, config).recommended_department == facilities


def test_asset_specificity_requires_confirmed_asset():
    facilities = _department("facilities")
    hostel = _department("hostel").model_copy(
        update={"responsibilities": frozenset({Issue.FURNITURE_DAMAGE})}
    )
    config = RoutingConfiguration(
        version="test-v1",
        departments=(hostel, facilities),
        policies=(_rule(facilities), _rule(hostel, asset_kind="chair")),
    )
    assert route_report(_report(), CATALOG, config).recommended_department == facilities
    assert (
        route_report(_report(asset_id=CHAIR.id), CATALOG, config).recommended_department == hostel
    )


@pytest.mark.parametrize(("rule_priority", "department_priority"), [(1, 0), (0, 1)])
def test_priorities_resolve_distinct_departments(rule_priority, department_priority):
    facilities = _department("facilities")
    hostel = _department("hostel").model_copy(
        update={
            "responsibilities": frozenset({Issue.FURNITURE_DAMAGE}),
            "routing_priority": department_priority,
        }
    )
    config = RoutingConfiguration(
        version="test-v1",
        departments=(facilities, hostel),
        policies=(_rule(facilities), _rule(hostel, priority=rule_priority)),
    )
    assert route_report(_report(), CATALOG, config).recommended_department == hostel


def test_coverage_and_disabled_policy_are_enforced():
    facilities = _department("facilities").model_copy(update={"coverage": (ACADEMIC_LOCATION,)})
    config = RoutingConfiguration(
        version="test-v1",
        departments=(facilities,),
        policies=(_rule(facilities),),
    )
    assert route_report(_report(), CATALOG, config).outcome == RoutingOutcome.NO_MATCH
    config = RoutingConfiguration(
        version="test-v1",
        departments=(facilities,),
        policies=(_rule(facilities, active=False),),
    )
    assert (
        route_report(
            _report(location=ACADEMIC_LOCATION),
            CATALOG,
            config,
        ).outcome
        == RoutingOutcome.NO_MATCH
    )


def test_duplicate_configuration_ids_and_malformed_inputs_are_rejected():
    with pytest.raises(ValidationError, match="Duplicate department ID"):
        item = _department("facilities")
        RoutingConfiguration(version="test-v1", departments=(item, item))
    with pytest.raises(ValidationError, match="Duplicate routing policy ID"):
        item = _rule(_department("facilities"))
        RoutingConfiguration(version="test-v1", policies=(item, item))
    with pytest.raises(ValidationError):
        CampusLocationRef.model_validate({"campus_id": "not-a-uuid"})
    with pytest.raises(ValidationError, match="A room requires its floor"):
        CampusLocationRef(campus_id=NORTH.id, room_id=HOSTEL_ROOM.id)
    with pytest.raises(ValidationError):
        _report("Invalid Category")
    with pytest.raises(ValidationError):
        IncidentReportInput(category=Issue.OTHER, location=HOSTEL_LOCATION, description="  ")


def test_builtin_labels_and_demo_provenance():
    assert set(ISSUE_LABELS) == set(Issue)
    assert all(
        department.is_demo and department.name.startswith("Demo ")
        for department in ROUTING.departments
    )
    result = route_report(
        _report(Issue.WIFI_NETWORK, CampusLocationRef(campus_id=SOUTH.id)), CATALOG, ROUTING
    )
    assert result.recommended_department == _department("it", SOUTH.id)


def test_custom_category_can_route_through_explicit_configuration():
    category = "printer-jam"
    department = _department("it").model_copy(update={"responsibilities": frozenset({category})})
    config = RoutingConfiguration(
        version="test-v1",
        departments=(department,),
        policies=(_rule(department, category=category),),
    )
    assert route_report(_report(category), CATALOG, config).recommended_department == department


def test_severity_does_not_change_routing():
    report = _report()
    critical = report.model_copy(update={"severity": IssueSeverity.CRITICAL})
    assert route_report(critical, CATALOG, ROUTING) == route_report(report, CATALOG, ROUTING)


def test_multiple_policies_for_one_department_do_not_create_a_tie():
    department = _department("facilities")
    config = RoutingConfiguration(
        version="test-v1",
        departments=(department,),
        policies=(_rule(department), _rule(department, id=demo_id("another-rule"))),
    )
    result = route_report(_report(), CATALOG, config)
    assert result.recommended_department == department
    assert result.eligible_departments == (department,)


def test_conflicting_triage_queues_do_not_choose_an_arbitrary_department():
    first = _department("triage")
    second = first.model_copy(update={"id": demo_id("second-triage"), "slug": "second-triage"})
    config = RoutingConfiguration(version="test-v1", departments=(first, second))
    result = route_report(_report(Issue.OTHER), CATALOG, config)
    assert result.triage_department is None
    assert result.reason_codes[-1] == RoutingReason.TRIAGE_QUEUE_TIED
    assert result.requires_manual_triage


def test_inactive_asset_cannot_influence_routing():
    catalog = CampusCatalog(
        assets=(CHAIR.model_copy(update={"active": False}),),
        universities=CATALOG.universities,
        campuses=CATALOG.campuses,
        buildings=CATALOG.buildings,
        floors=CATALOG.floors,
        rooms=CATALOG.rooms,
    )
    result = route_report(_report(asset_id=CHAIR.id), catalog, ROUTING)
    assert result.outcome == RoutingOutcome.INVALID_INPUT
    assert result.reason_codes == (LocationIssue.INACTIVE_ASSET,)
