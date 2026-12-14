"""Version-safe administration of campus departments and routing policies."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.errors import BusinessRuleError, ConflictError
from app.modules.campus.contracts import DomainContract, Slug
from app.modules.campus_operations.configuration import (
    current_configuration,
    publish,
    validate_publication,
)
from app.modules.campus_operations.models import CampusSite, CampusWorkOrder
from app.modules.campus_operations.schemas import Role
from app.modules.campus_operations.service import require_membership
from app.modules.incidents.contracts import IncidentReportInput
from app.modules.routing.contracts import RoutingConfiguration, RoutingDecision
from app.modules.routing.service import route_report


class ConfigurationChange(DomainContract):
    expected_version: Slug
    configuration: RoutingConfiguration


class ConfigurationPreview(ConfigurationChange):
    report: IncidentReportInput


def read(db: Session, campus_id: UUID, actor_id: UUID) -> RoutingConfiguration:
    require_membership(db, campus_id, actor_id, Role.ADMIN)
    return current_configuration(db, campus_id)[1]


def preview(
    db: Session, campus_id: UUID, actor_id: UUID, data: ConfigurationPreview
) -> RoutingDecision:
    require_membership(db, campus_id, actor_id, Role.ADMIN)
    catalog, current = current_configuration(db, campus_id)
    if data.expected_version != current.version:
        raise ConflictError("The campus configuration changed. Reload before continuing.")
    if data.report.location.campus_id != campus_id:
        raise BusinessRuleError("Select a location within this campus.")
    try:
        validate_publication(campus_id, catalog, data.configuration)
    except ValueError as exc:
        raise BusinessRuleError(str(exc)) from exc
    return route_report(data.report, catalog, data.configuration)


def replace(
    db: Session, campus_id: UUID, actor_id: UUID, data: ConfigurationChange
) -> RoutingConfiguration:
    require_membership(db, campus_id, actor_id, Role.ADMIN, lock=True)
    db.execute(select(CampusSite.id).where(CampusSite.id == campus_id).with_for_update())
    catalog, current = current_configuration(db, campus_id)
    if data.expected_version != current.version:
        raise ConflictError("The campus configuration changed. Reload before continuing.")
    if data.configuration.version == current.version:
        raise BusinessRuleError("Choose a new version before publishing.")
    next_active = {item.id for item in data.configuration.departments if item.active}
    deactivated = {item.id for item in current.departments if item.active} - next_active
    if deactivated and db.scalar(
        select(CampusWorkOrder.id)
        .where(
            CampusWorkOrder.campus_id == campus_id,
            CampusWorkOrder.department_id.in_(deactivated),
            CampusWorkOrder.status.notin_(("verified", "cancelled")),
        )
        .limit(1)
    ):
        raise ConflictError("Close or reassign open work orders before deactivating a department.")
    try:
        publish(db, campus_id, catalog, data.configuration)
        db.commit()
    except ValueError as exc:
        raise BusinessRuleError(str(exc)) from exc
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("An identifier or department slug is already in use.") from exc
    return data.configuration
