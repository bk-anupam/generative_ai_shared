from app.modules.campus.catalog import CampusCatalog, LocationValidationError
from app.modules.campus.contracts import CampusDepartment, CampusLocationRef
from app.modules.incidents.contracts import IncidentReportInput, IssueCategory
from app.modules.routing.contracts import (
    RoutingConfidence,
    RoutingConfiguration,
    RoutingDecision,
    RoutingOutcome,
    RoutingPolicy,
    RoutingReason,
)

Rank = tuple[int, int, int, int]


def _covers(department: CampusDepartment, location: CampusLocationRef) -> bool:
    return not department.coverage or any(scope.covers(location) for scope in department.coverage)


def _triage_decision(
    config: RoutingConfiguration,
    location: CampusLocationRef,
    *,
    outcome: RoutingOutcome,
    reason: RoutingReason,
    explanation: str,
    candidates: tuple[CampusDepartment, ...] = (),
    winning_policies: tuple[RoutingPolicy, ...] = (),
) -> RoutingDecision:
    queues = [
        department
        for department in config.departments
        if department.active
        and department.is_triage
        and department.campus_id == location.campus_id
        and _covers(department, location)
    ]
    highest = max((queue.routing_priority for queue in queues), default=None)
    best = [queue for queue in queues if queue.routing_priority == highest]
    if len(best) == 1:
        queue_reason = RoutingReason.TRIAGE_QUEUE_AVAILABLE
        queue_explanation = "A configured campus triage queue is available for manual review."
    elif best:
        queue_reason = RoutingReason.TRIAGE_QUEUE_TIED
        queue_explanation = "Multiple campus triage queues share the highest priority."
    else:
        queue_reason = RoutingReason.TRIAGE_QUEUE_UNAVAILABLE
        queue_explanation = "No configured campus triage queue covers this location."
    return RoutingDecision(
        outcome=outcome,
        eligible_departments=candidates,
        triage_department=best[0] if len(best) == 1 else None,
        reason_codes=(reason, queue_reason),
        explanations=(explanation, queue_explanation),
        policy_version=config.version,
        winning_policy_ids=tuple(sorted(policy.id for policy in winning_policies)),
        confidence=(
            RoutingConfidence.TIED_BEST
            if outcome == RoutingOutcome.AMBIGUOUS
            else RoutingConfidence.NONE
        ),
        requires_manual_triage=True,
    )


def route_report(
    report: IncidentReportInput, catalog: CampusCatalog, config: RoutingConfiguration
) -> RoutingDecision:
    """Return a recommendation from versioned configuration without mutating the input."""
    try:
        asset = catalog.resolve(report.location, report.asset_id)
    except LocationValidationError as error:
        return RoutingDecision(
            outcome=RoutingOutcome.INVALID_INPUT,
            reason_codes=(error.issue,),
            explanations=(str(error),),
            policy_version=config.version,
            confidence=RoutingConfidence.NONE,
            requires_manual_triage=False,
        )

    if report.category == IssueCategory.OTHER:
        return _triage_decision(
            config,
            report.location,
            outcome=RoutingOutcome.NO_MATCH,
            reason=RoutingReason.UNCLASSIFIED_ISSUE,
            explanation="The issue is unclassified and requires manual review.",
        )

    eligible = {
        department.id: department
        for department in config.departments
        if department.campus_id == report.location.campus_id
        and department.active
        and not department.is_triage
        and report.category in department.responsibilities
        and _covers(department, report.location)
    }
    ranks: dict[CampusDepartment, Rank] = {}
    best_rules: dict[CampusDepartment, list[RoutingPolicy]] = {}
    for policy in config.policies:
        department = eligible.get(policy.department_id)
        if department is None or not policy.active or policy.category != report.category:
            continue
        if not policy.scope.covers(report.location):
            continue
        if policy.asset_kind is not None and (asset is None or asset.kind != policy.asset_kind):
            continue
        rank = (
            len(policy.scope.path),
            int(policy.asset_kind is not None),
            policy.priority,
            department.routing_priority,
        )
        if department not in ranks or rank > ranks[department]:
            ranks[department] = rank
            best_rules[department] = [policy]
        elif rank == ranks[department]:
            best_rules[department].append(policy)

    if not ranks:
        return _triage_decision(
            config,
            report.location,
            outcome=RoutingOutcome.NO_MATCH,
            reason=RoutingReason.NO_ELIGIBLE_POLICY,
            explanation="No active campus department has a matching routing policy.",
        )

    candidates = tuple(
        sorted(
            ranks,
            key=lambda department: (
                tuple(-value for value in ranks[department]),
                department.slug,
                department.id,
            ),
        )
    )
    winner = candidates[0]
    winning_policies = tuple(
        policy
        for department in candidates
        if ranks[department] == ranks[winner]
        for policy in best_rules[department]
    )
    if len(candidates) > 1 and ranks[candidates[1]] == ranks[winner]:
        return _triage_decision(
            config,
            report.location,
            outcome=RoutingOutcome.AMBIGUOUS,
            reason=RoutingReason.TIED_BEST_POLICIES,
            explanation="Multiple eligible departments share the highest policy rank.",
            candidates=candidates,
            winning_policies=winning_policies,
        )
    return RoutingDecision(
        outcome=RoutingOutcome.MATCHED,
        recommended_department=winner,
        eligible_departments=candidates,
        reason_codes=(RoutingReason.UNIQUE_BEST_POLICY,),
        explanations=("One eligible department has the highest applicable policy rank.",),
        policy_version=config.version,
        winning_policy_ids=tuple(sorted(policy.id for policy in winning_policies)),
        confidence=RoutingConfidence.UNIQUE_BEST,
        requires_manual_triage=False,
    )
