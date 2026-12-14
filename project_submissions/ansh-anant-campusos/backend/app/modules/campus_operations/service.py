import hashlib
import json
import re
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import Select, String, and_, cast, func, literal, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.common.time import utc_now
from app.core.config import get_settings
from app.core.errors import BusinessRuleError, ConflictError, InvalidTransitionError, NotFoundError
from app.integrations.storage.base import StorageService
from app.modules.campus_operations.configuration import current_configuration, read_catalog
from app.modules.campus_operations.models import (
    CampusIncident,
    CampusIncidentEvent,
    CampusIncidentEvidence,
    CampusMembership,
    CampusNoticeReceipt,
    CampusPolicySnapshot,
    CampusSite,
    CampusWorkOrder,
    OperationsDepartment,
)
from app.modules.campus_operations.schemas import (
    Action,
    AssetHistory,
    CampusAccess,
    DirectoryHit,
    EventRead,
    ExplorerRead,
    IncidentRead,
    IncidentSearchHit,
    NoticeRead,
    RecurringIssue,
    ReviewInsights,
    Role,
    SubmitIncident,
    TransitionCommand,
)
from app.modules.evidence.image_validation import validate_and_clean_image
from app.modules.incidents.contracts import ISSUE_LABELS, IncidentReportInput
from app.modules.routing.contracts import RoutingDecision, RoutingOutcome
from app.modules.routing.service import route_report
from app.modules.users.models import User

Records = tuple[CampusIncident, CampusWorkOrder | None, OperationsDepartment | None]

STAFF_TRANSITIONS = {
    Action.ACKNOWLEDGE: ({"assigned", "reopened"}, "acknowledged", "in_progress"),
    Action.START: ({"acknowledged"}, "in_progress", "in_progress"),
    Action.PROPOSE_COMPLETION: ({"in_progress"}, "completion_proposed", "awaiting_verification"),
}


def memberships(db: Session, user_id: UUID, *, scoped: bool = True) -> list[CampusAccess]:
    rows = db.execute(
        select(CampusMembership, CampusSite, OperationsDepartment.name)
        .join(CampusSite, CampusSite.id == CampusMembership.campus_id)
        .outerjoin(
            OperationsDepartment,
            and_(
                OperationsDepartment.campus_id == CampusMembership.campus_id,
                OperationsDepartment.id == CampusMembership.department_id,
                OperationsDepartment.active.is_(True),
            ),
        )
        .where(CampusMembership.user_id == user_id, CampusMembership.active.is_(True))
        .order_by(CampusSite.name, CampusSite.id)
    )
    return [
        CampusAccess(
            campus_id=site.id,
            campus_name=site.name,
            role=Role(member.role),
            is_demo=site.is_demo,
            department_name=department_name,
        )
        for member, site, department_name in rows
        if (member.role != Role.STAFF or department_name is not None)
        and (not scoped or db.info.get("campus_portal") in (None, member.role))
    ]


def enroll_demo_student(db: Session, user_id: UUID) -> list[CampusAccess]:
    settings = get_settings()
    if db.info.get("campus_portal") not in (None, Role.STUDENT):
        raise NotFoundError("Student self-enrollment is unavailable for this portal.")
    if settings.is_production or not settings.enable_simulation:
        raise NotFoundError("Student self-enrollment is unavailable for this campus.")
    db.execute(select(User.id).where(User.id == user_id).with_for_update())
    existing = db.scalar(
        select(CampusMembership.user_id).where(CampusMembership.user_id == user_id).limit(1)
    )
    if existing is not None:
        return memberships(db, user_id)
    campus = db.scalar(
        select(CampusSite)
        .where(
            CampusSite.is_demo.is_(True),
            select(CampusPolicySnapshot.campus_id)
            .where(CampusPolicySnapshot.campus_id == CampusSite.id)
            .exists(),
        )
        .order_by(CampusSite.name, CampusSite.id)
        .limit(1)
    )
    if campus is None:
        raise NotFoundError("The demo campus has not been provisioned.")
    db.add(CampusMembership(campus_id=campus.id, user_id=user_id, role=Role.STUDENT, active=True))
    db.commit()
    return memberships(db, user_id)


def can_access_portal(db: Session, user_id: UUID, role: Role) -> bool:
    return any(access.role == role for access in memberships(db, user_id, scoped=False))


def require_membership(
    db: Session, campus_id: UUID, user_id: UUID, role: Role | None = None, *, lock: bool = False
) -> CampusMembership:
    query = select(CampusMembership).where(
        CampusMembership.campus_id == campus_id,
        CampusMembership.user_id == user_id,
        CampusMembership.active.is_(True),
    )
    if lock:
        query = query.with_for_update()
    member = db.scalar(query)
    if (
        member is None
        or (role is not None and member.role != role)
        or db.info.get("campus_portal") not in (None, member.role)
    ):
        raise NotFoundError("Campus workspace not found.")
    if member.role == Role.STAFF:
        department = db.get(OperationsDepartment, member.department_id)
        if department is None or not department.active:
            raise NotFoundError("Campus workspace not found.")
    return member


def _scoped_records(member: CampusMembership) -> Select[Records]:
    query = (
        select(CampusIncident, CampusWorkOrder, OperationsDepartment)
        .outerjoin(
            CampusWorkOrder,
            and_(
                CampusWorkOrder.incident_id == CampusIncident.id,
                CampusWorkOrder.campus_id == CampusIncident.campus_id,
            ),
        )
        .outerjoin(
            OperationsDepartment,
            and_(
                OperationsDepartment.id == CampusWorkOrder.department_id,
                OperationsDepartment.campus_id == CampusIncident.campus_id,
            ),
        )
        .where(CampusIncident.campus_id == member.campus_id)
    )
    if member.role == Role.STUDENT:
        query = query.where(CampusIncident.reporter_id == member.user_id)
    if member.role == Role.STAFF:
        query = query.where(CampusWorkOrder.department_id == member.department_id)
    return query


def _record(db: Session, member: CampusMembership, incident_id: UUID, *, lock: bool = False):
    query = _scoped_records(member).where(CampusIncident.id == incident_id)
    if lock:
        query = query.with_for_update(of=CampusIncident)
    row = db.execute(query).first()
    if row is None:
        raise NotFoundError("Incident not found.")
    return row


def scoped_incident(
    db: Session, member: CampusMembership, incident_id: UUID, *, lock: bool = False
) -> CampusIncident:
    return _record(db, member, incident_id, lock=lock)[0]


def _read(
    incident: CampusIncident, order: CampusWorkOrder | None, department: OperationsDepartment | None
) -> IncidentRead:
    return IncidentRead(
        id=incident.id,
        category=incident.category,
        description=incident.description,
        location_label=incident.location_label,
        status=incident.status,
        version=incident.version,
        policy_version=incident.policy_version,
        routing_outcome=incident.routing_decision["outcome"],
        winning_policy_ids=tuple(
            UUID(item) for item in incident.routing_decision["winning_policy_ids"]
        ),
        department_name=department.name if department else None,
        department_id=order.department_id if order else None,
        work_status=order.status if order else None,
        created_at=incident.created_at,
        approved_complaint=incident.approved_complaint,
    )


def list_incidents(db: Session, member: CampusMembership, offset: int) -> list[IncidentRead]:
    return [
        _read(*row)
        for row in db.execute(
            _scoped_records(member)
            .order_by(CampusIncident.created_at.desc(), CampusIncident.id)
            .offset(offset)
            .limit(50)
        )
    ]


def search_incidents(db: Session, member: CampusMembership, term: str) -> list[IncidentSearchHit]:
    term = term.strip()
    if len(term) < 3:
        return []
    rows = db.execute(
        _scoped_records(member)
        .where(
            or_(
                CampusIncident.description.icontains(term, autoescape=True),
                CampusIncident.location_label.icontains(term, autoescape=True),
                CampusIncident.category.icontains(term.replace(" ", "-"), autoescape=True),
                cast(CampusIncident.id, String).istartswith(term, autoescape=True),
            )
        )
        .order_by(CampusIncident.created_at.desc(), CampusIncident.id)
        .limit(8)
    )
    categories = read_catalog(db, member.campus_id, include_departments=False).categories
    return [
        IncidentSearchHit(
            id=incident.id,
            category=categories.get(incident.category, incident.category),
            location_label=incident.location_label,
            status=incident.status,
        )
        for incident, _, _ in rows
    ]


def search_directory(db: Session, member: CampusMembership, term: str) -> list[DirectoryHit]:
    from app.modules.campus_operations.knowledge import retrieve

    catalog, config = current_configuration(db, member.campus_id)
    needle = term.casefold().strip()
    assets = [
        DirectoryHit(kind="asset", id=item.id, title=item.name, detail=item.kind)
        for item in catalog.assets
        if item.active
        and item.location.campus_id == member.campus_id
        and (needle in item.name.casefold() or needle in item.kind.casefold())
    ][:5]
    departments = [
        DirectoryHit(kind="department", id=item.id, title=item.name, detail="Campus department")
        for item in config.departments
        if item.active
        and needle in item.name.casefold()
        and (member.role != Role.STAFF or item.id == member.department_id)
    ][:5]
    sources = [
        DirectoryHit(kind="guidance", id=item.id, title=item.title, detail=item.excerpt)
        for item in retrieve(db, member.campus_id, member.user_id, term)
    ]
    return assets + departments + sources


def asset_history(db: Session, member: CampusMembership, asset_id: UUID) -> AssetHistory:
    catalog, _ = current_configuration(db, member.campus_id)
    item = next(
        (
            asset
            for asset in catalog.assets
            if asset.id == asset_id
            and asset.location.campus_id == member.campus_id
            and asset.active
        ),
        None,
    )
    if item is None:
        raise NotFoundError("Campus asset not found.")
    names = {
        record.id: record.name
        for group in (catalog.campuses, catalog.buildings, catalog.floors, catalog.rooms)
        for record in group
    }
    rows = db.execute(
        _scoped_records(member)
        .where(CampusIncident.asset_id == asset_id)
        .order_by(CampusIncident.created_at.desc(), CampusIncident.id)
        .limit(25)
    )
    labels = read_catalog(db, member.campus_id, include_departments=False).categories
    return AssetHistory(
        id=item.id,
        name=item.name,
        kind=item.kind,
        location=" / ".join(names[value] for value in item.location.path),
        reports=[
            IncidentSearchHit(
                id=incident.id,
                category=labels.get(incident.category, incident.category),
                location_label=incident.location_label,
                status=incident.status,
            )
            for incident, _, _ in rows
        ],
    )


def _owned_report_matches(
    db: Session, campus_id: UUID, user_id: UUID, report: IncidentReportInput
) -> list[IncidentSearchHit]:
    terms = set(re.findall(r"[^\W_]{3,}", report.description.casefold()))
    if not terms:
        return []
    candidates = db.scalars(
        select(CampusIncident)
        .where(
            CampusIncident.campus_id == campus_id,
            CampusIncident.reporter_id == user_id,
            CampusIncident.category == report.category,
            CampusIncident.location == report.location.model_dump(mode="json"),
            CampusIncident.asset_id == report.asset_id,
            CampusIncident.status.not_in(("resolved", "cancelled")),
            CampusIncident.created_at >= utc_now() - timedelta(days=30),
        )
        .order_by(CampusIncident.created_at.desc(), CampusIncident.id)
        .limit(50)
    )
    matches = []
    for candidate in candidates:
        other = set(re.findall(r"[^\W_]{3,}", candidate.description.casefold()))
        overlap = len(terms & other) / len(terms | other)
        if overlap >= 0.75:
            matches.append((overlap, candidate))
    matches.sort(key=lambda match: match[0], reverse=True)
    category = ISSUE_LABELS.get(report.category, report.category)
    return [
        IncidentSearchHit(
            id=incident.id,
            category=category,
            location_label=incident.location_label,
            status=incident.status,
        )
        for _, incident in matches[:3]
    ]


def review_insights(
    db: Session, campus_id: UUID, user_id: UUID, report: IncidentReportInput
) -> ReviewInsights:
    decision = preview_routing(db, campus_id, user_id, report)
    building = report.location.building_id
    related = 0
    if building and decision.outcome != RoutingOutcome.INVALID_INPUT:
        related = (
            db.scalar(
                select(func.count())
                .select_from(CampusIncident)
                .where(
                    CampusIncident.campus_id == campus_id,
                    CampusIncident.category == report.category,
                    CampusIncident.location["building_id"].astext == str(building),
                    CampusIncident.created_at >= utc_now() - timedelta(days=30),
                )
            )
            or 0
        )
    return ReviewInsights(
        priority="Department review requested"
        if report.severity in {"high", "critical"}
        else "Standard review",
        related_building_reports=related if related >= 3 else None,
        possible_duplicates=_owned_report_matches(db, campus_id, user_id, report)
        if decision.outcome != RoutingOutcome.INVALID_INPUT
        else [],
    )


def status_totals(db: Session, member: CampusMembership) -> dict[str, int]:
    incidents = (
        _scoped_records(member).with_only_columns(CampusIncident.status.label("status")).subquery()
    )
    return dict(
        db.execute(select(incidents.c.status, func.count()).group_by(incidents.c.status))
        .tuples()
        .all()
    )


def explore(db: Session, campus_id: UUID, user_id: UUID, location_id: UUID | None) -> ExplorerRead:
    require_membership(db, campus_id, user_id, Role.ADMIN)
    catalog = read_catalog(db, campus_id, include_departments=False)
    option = next((entry for entry in catalog.locations if entry.path[-1] == location_id), None)
    if location_id is not None and option is None:
        raise NotFoundError("Campus explorer location not found.")
    query = (
        select(CampusIncident.category, CampusIncident.status, func.count())
        .where(CampusIncident.campus_id == campus_id)
        .group_by(CampusIncident.category, CampusIncident.status)
    )
    if option:
        path = zip(("campus_id", "building_id", "floor_id", "room_id"), option.path, strict=False)
        query = query.where(
            *(CampusIncident.location[key].astext == str(identifier) for key, identifier in path)
        )
    categories: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for category, status, count in db.execute(query):
        label = catalog.categories.get(category, category)
        categories[label] = categories.get(label, 0) + count
        statuses[status] = statuses.get(status, 0) + count
    snapshot, _ = current_configuration(db, campus_id)
    names = {str(building.id): building.name for building in snapshot.buildings}
    building_id = CampusIncident.location["building_id"].astext
    repeat_query = (
        select(
            CampusIncident.category,
            building_id,
            func.count(),
            func.count().filter(CampusIncident.status.notin_(("resolved", "cancelled"))),
        )
        .where(
            CampusIncident.campus_id == campus_id,
            CampusIncident.created_at >= utc_now() - timedelta(days=30),
            building_id.is_not(None),
        )
        .group_by(CampusIncident.category, building_id)
        .having(func.count() >= 2)
        .order_by(func.count().desc(), CampusIncident.category, building_id)
        .limit(10)
    )
    if option:
        repeat_query = repeat_query.where(
            *(
                CampusIncident.location[key].astext == str(identifier)
                for key, identifier in zip(
                    ("campus_id", "building_id", "floor_id", "room_id"), option.path, strict=False
                )
            )
        )
    return ExplorerRead(
        location_label=option.label if option else "Entire campus",
        categories=categories,
        statuses=statuses,
        recurring_issues=[
            RecurringIssue(
                category=catalog.categories.get(category, category),
                building=names.get(building, "Archived building"),
                reports=count,
                open_reports=open_count,
            )
            for category, building, count, open_count in db.execute(repeat_query)
        ],
    )


def preview_routing(
    db: Session, campus_id: UUID, actor_id: UUID, report: IncidentReportInput
) -> RoutingDecision:
    require_membership(db, campus_id, actor_id, Role.STUDENT)
    if report.location.campus_id != campus_id:
        raise BusinessRuleError("The location must belong to the selected campus.")
    catalog, config = current_configuration(db, campus_id)
    return route_report(report, catalog, config)


def get_incident(db: Session, member: CampusMembership, incident_id: UUID) -> IncidentRead:
    return _read(*_record(db, member, incident_id))


def list_events(db: Session, member: CampusMembership, incident_id: UUID) -> list[EventRead]:
    _record(db, member, incident_id)
    return [
        EventRead.model_validate(event, from_attributes=True)
        for event in db.scalars(
            select(CampusIncidentEvent)
            .where(
                CampusIncidentEvent.campus_id == member.campus_id,
                CampusIncidentEvent.incident_id == incident_id,
            )
            .order_by(CampusIncidentEvent.version.desc())
            .limit(100)
        )
    ]


def _notice_ids(member: CampusMembership) -> Select[tuple[UUID]]:
    allowed = _scoped_records(member).with_only_columns(CampusIncident.id)
    query = select(CampusIncidentEvent.id).where(
        CampusIncidentEvent.campus_id == member.campus_id,
        CampusIncidentEvent.incident_id.in_(allowed),
    )
    if member.role == Role.STUDENT:
        return query.where(
            or_(
                CampusIncidentEvent.actor_id != member.user_id,
                CampusIncidentEvent.action == "submit",
            )
        )
    return query.where(CampusIncidentEvent.actor_id != member.user_id)


def list_notices(db: Session, member: CampusMembership) -> list[NoticeRead]:
    return [
        NoticeRead(
            id=event.id,
            incident_id=event.incident_id,
            action=event.action,
            status=event.status,
            created_at=event.created_at,
            is_read=receipt is not None,
        )
        for event, receipt in db.execute(
            select(CampusIncidentEvent, CampusNoticeReceipt.event_id)
            .outerjoin(
                CampusNoticeReceipt,
                and_(
                    CampusNoticeReceipt.event_id == CampusIncidentEvent.id,
                    CampusNoticeReceipt.user_id == member.user_id,
                ),
            )
            .where(CampusIncidentEvent.id.in_(_notice_ids(member)))
            .order_by(CampusIncidentEvent.created_at.desc(), CampusIncidentEvent.id.desc())
            .limit(50)
        )
    ]


def mark_notices_read(db: Session, member: CampusMembership, event_id: UUID | None) -> None:
    allowed = _notice_ids(member)
    if event_id is not None:
        allowed = allowed.where(CampusIncidentEvent.id == event_id)
        if db.scalar(allowed) is None:
            raise NotFoundError("Update not found.")
    rows = allowed.add_columns(literal(member.user_id))
    db.execute(
        insert(CampusNoticeReceipt)
        .from_select(["event_id", "user_id"], rows)
        .on_conflict_do_nothing()
    )
    db.commit()


def _event(
    db: Session, incident: CampusIncident, actor_id: UUID, action: str, note: str | None = None
) -> None:
    db.add(
        CampusIncidentEvent(
            campus_id=incident.campus_id,
            incident_id=incident.id,
            actor_id=actor_id,
            version=incident.version,
            status=incident.status,
            action=action,
            note=note,
        )
    )


def submit(
    db: Session,
    campus_id: UUID,
    actor_id: UUID,
    data: SubmitIncident,
    *,
    storage: StorageService | None = None,
    photos: tuple[bytes, ...] = (),
) -> IncidentRead:
    member = require_membership(db, campus_id, actor_id, Role.STUDENT, lock=True)
    if data.location.campus_id != campus_id:
        raise BusinessRuleError("The location must belong to the selected campus.")
    if data.evidence_ids:
        raise BusinessRuleError("Campus evidence attachments are currently unavailable.")
    approval = data.approved_complaint
    if len(photos) > 5 or (photos and (approval is None or storage is None)):
        raise BusinessRuleError("Attach up to five photos to an approved complaint.")
    if (
        approval
        and tuple(hashlib.sha256(photo).hexdigest() for photo in photos) != approval.evidence_sha256
    ):
        raise BusinessRuleError("The attachments changed. Review the complaint again.")
    payload = data.model_dump(mode="json", exclude={"request_id", "approved_complaint"})
    approved_payload = approval.model_dump(mode="json") if approval else None
    confirmed = {**payload, "approved_complaint": approved_payload} if approval else payload
    checksum = hashlib.sha256(json.dumps(confirmed, sort_keys=True).encode()).hexdigest()
    existing = db.scalar(
        select(CampusIncident).where(
            CampusIncident.campus_id == campus_id,
            CampusIncident.reporter_id == actor_id,
            CampusIncident.request_id == data.request_id,
        )
    )
    if existing is not None:
        if existing.payload_sha256 != checksum:
            raise ConflictError("This submission ID was used for a different report.")
        return get_incident(db, member, existing.id)

    db.execute(select(CampusSite.id).where(CampusSite.id == campus_id).with_for_update(read=True))
    catalog, config = current_configuration(db, campus_id)
    decision = route_report(IncidentReportInput.model_validate(payload), catalog, config)
    if decision.outcome == RoutingOutcome.INVALID_INPUT:
        raise BusinessRuleError(decision.explanations[0], {"reason": decision.reason_codes[0]})
    labels = {
        entry.id: entry.name
        for records in (catalog.campuses, catalog.buildings, catalog.floors, catalog.rooms)
        for entry in records
    }
    target = decision.recommended_department
    if approval and (
        approval.policy_version != decision.policy_version
        or approval.department_id != (target.id if target else None)
    ):
        raise ConflictError("Campus routing changed. Review the complaint again.")
    incident = CampusIncident(
        campus_id=campus_id,
        reporter_id=actor_id,
        request_id=data.request_id,
        payload_sha256=checksum,
        category=data.category,
        description=data.description,
        severity=data.severity,
        location=data.location.model_dump(mode="json"),
        location_label=" / ".join(labels[item] for item in data.location.path),
        asset_id=data.asset_id,
        status="assigned" if target else "triage",
        policy_version=config.version,
        routing_decision=decision.model_dump(mode="json"),
        approved_complaint=approved_payload,
    )
    db.add(incident)
    db.flush()
    if target is not None:
        db.add(
            CampusWorkOrder(
                campus_id=campus_id,
                incident_id=incident.id,
                department_id=target.id,
                status="assigned",
            )
        )
    _event(db, incident, actor_id, "submit")
    stored: list[str] = []
    try:
        if storage is not None:
            checksums: set[str] = set()
            for photo in photos:
                image = validate_and_clean_image(photo, max_bytes=get_settings().max_upload_bytes)
                if image.checksum in checksums:
                    continue
                checksums.add(image.checksum)
                evidence_id = uuid4()
                key = f"campus/{campus_id}/{incident.id}/{evidence_id}.{image.extension}"
                storage.save(key, image.data)
                stored.append(key)
                db.add(
                    CampusIncidentEvidence(
                        id=evidence_id,
                        campus_id=campus_id,
                        incident_id=incident.id,
                        uploader_id=actor_id,
                        kind="report",
                        storage_key=key,
                        mime_type=image.mime_type,
                        checksum=image.checksum,
                    )
                )
        db.commit()
    except Exception:
        db.rollback()
        if storage is not None:
            for key in stored:
                storage.delete(key)
        raise
    return get_incident(db, member, incident.id)


def transition(
    db: Session, campus_id: UUID, actor_id: UUID, incident_id: UUID, command: TransitionCommand
) -> IncidentRead:
    action = command.action
    role = (
        Role.ADMIN
        if action == Action.ASSIGN
        else Role.STAFF
        if action in STAFF_TRANSITIONS or action == Action.REQUEST_CLARIFICATION
        else Role.STUDENT
    )
    member = require_membership(db, campus_id, actor_id, role, lock=True)
    incident, order, _ = _record(db, member, incident_id, lock=True)
    if incident.version != command.version:
        raise ConflictError("This incident changed. Refresh and try again.")
    pending_clarification = (
        db.scalar(
            select(CampusIncidentEvent.action).where(
                CampusIncidentEvent.campus_id == campus_id,
                CampusIncidentEvent.incident_id == incident.id,
                CampusIncidentEvent.version == incident.version,
            )
        )
        == Action.REQUEST_CLARIFICATION
    )
    if action == Action.CANCEL:
        if not (
            incident.status == "triage"
            or (incident.status == "assigned" and order is not None and order.status == "assigned")
        ):
            raise InvalidTransitionError("A report can only be cancelled before work is accepted.")
        incident.status = "cancelled"
        if order is not None:
            order.status = "cancelled"
    elif action in {Action.REQUEST_CLARIFICATION, Action.RESPOND_CLARIFICATION}:
        if order is None or order.status not in {
            "assigned",
            "acknowledged",
            "in_progress",
            "reopened",
        }:
            raise InvalidTransitionError("Clarification is only available on active work orders.")
        if pending_clarification != (action == Action.RESPOND_CLARIFICATION):
            raise InvalidTransitionError("There is no matching clarification action available.")
        if command.note is None:
            raise BusinessRuleError("Enter a clarification question or response.")
    elif pending_clarification:
        raise InvalidTransitionError("Wait for the student to answer the clarification request.")
    elif action == Action.ASSIGN:
        db.execute(
            select(CampusSite.id).where(CampusSite.id == campus_id).with_for_update(read=True)
        )
        department = db.scalar(
            select(OperationsDepartment).where(
                OperationsDepartment.campus_id == campus_id,
                OperationsDepartment.id == command.department_id,
                OperationsDepartment.active.is_(True),
            )
        )
        if department is None:
            raise NotFoundError("Department not found.")
        if order is not None or incident.status != "triage":
            raise InvalidTransitionError("Only incidents awaiting triage can be assigned.")
        db.add(
            CampusWorkOrder(
                campus_id=campus_id,
                incident_id=incident.id,
                department_id=department.id,
                status="assigned",
            )
        )
        incident.status = "assigned"
    elif order is None:
        raise InvalidTransitionError("An assigned work order is required.")
    elif action in STAFF_TRANSITIONS:
        allowed, work_status, incident_status = STAFF_TRANSITIONS[action]
        if order.status not in allowed:
            raise InvalidTransitionError("The work order cannot take this action.")
        if action == Action.PROPOSE_COMPLETION and command.note is None:
            raise BusinessRuleError("Describe the work completed.")
        order.status, incident.status = work_status, incident_status
    else:
        if order.status != "completion_proposed":
            raise InvalidTransitionError("The work order is not awaiting verification.")
        if action == Action.DISPUTE and command.note is None:
            raise BusinessRuleError("Explain why the issue needs more work.")
        order.status = "verified" if action == Action.VERIFY else "reopened"
        incident.status = "resolved" if action == Action.VERIFY else "reopened"

    incident.version += 1
    _event(db, incident, actor_id, action, command.note)
    db.commit()
    return get_incident(db, member, incident_id)
