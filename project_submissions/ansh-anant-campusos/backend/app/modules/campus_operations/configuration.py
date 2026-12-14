from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ConflictError, ServiceUnavailableError
from app.modules.campus.catalog import CampusCatalog
from app.modules.campus.contracts import CampusLocationRef
from app.modules.campus_operations.models import (
    CampusPolicySnapshot,
    CampusSite,
    OperationsDepartment,
)
from app.modules.campus_operations.schemas import CatalogRead, DepartmentOption, LocationOption
from app.modules.incidents.contracts import ISSUE_LABELS
from app.modules.routing.contracts import RoutingConfiguration


def validate_publication(
    campus_id: UUID, catalog: CampusCatalog, configuration: RoutingConfiguration
) -> None:
    catalog.resolve(CampusLocationRef(campus_id=campus_id))
    departments = {item.id: item for item in configuration.departments}
    for department in configuration.departments:
        if department.campus_id != campus_id:
            raise ValueError("A published version contains departments from another campus.")
        for scope in department.coverage:
            catalog.resolve(scope)
    for policy in configuration.policies:
        department = departments.get(policy.department_id)
        if department is None or policy.scope.campus_id != department.campus_id:
            raise ValueError("A policy must target a department in its own campus.")
        if department.is_triage or policy.category not in department.responsibilities:
            raise ValueError("A policy must match a working department's responsibilities.")
        catalog.resolve(policy.scope)


def publish(
    db: Session, campus_id: UUID, catalog: CampusCatalog, configuration: RoutingConfiguration
) -> None:
    """Publish a trusted configuration within the caller's transaction."""
    validate_publication(campus_id, catalog, configuration)
    campus = db.scalar(select(CampusSite).where(CampusSite.id == campus_id).with_for_update())
    if campus is None:
        raise ValueError("Register the campus before publishing policy.")
    if campus.is_demo and not any(
        item.id == campus_id and item.name.startswith("Demo ") for item in catalog.campuses
    ):
        raise ValueError("Demo campus fixtures must be labelled.")
    if any(item.is_demo != campus.is_demo for item in configuration.departments):
        raise ValueError("Department demo mode must agree with the campus.")
    payload = {
        "catalog": catalog.model_dump(mode="json"),
        "configuration": configuration.model_dump(mode="json"),
    }
    # Canonicalize unordered responsibilities for idempotent publication across process restarts.
    for item in payload["configuration"]["departments"]:
        item["responsibilities"].sort()
    current = db.get(CampusPolicySnapshot, (campus_id, configuration.version))
    if current is not None:
        if any(getattr(current, key) != value for key, value in payload.items()):
            raise ConflictError("A published policy version cannot be edited.")
        return

    sequence = db.scalar(
        select(CampusPolicySnapshot.sequence)
        .where(CampusPolicySnapshot.campus_id == campus_id)
        .order_by(CampusPolicySnapshot.sequence.desc())
        .limit(1)
    )
    existing = {
        item.id: item
        for item in db.scalars(
            select(OperationsDepartment).where(OperationsDepartment.campus_id == campus_id)
        )
    }
    for entry in configuration.departments:
        department = existing.pop(entry.id, None)
        if department is None:
            db.add(
                OperationsDepartment(
                    id=entry.id,
                    campus_id=campus_id,
                    name=entry.name,
                    slug=entry.slug,
                    active=entry.active,
                )
            )
        else:
            department.name = entry.name
            department.slug = entry.slug
            department.active = entry.active
    for department in existing.values():
        department.active = False
    db.add(
        CampusPolicySnapshot(
            campus_id=campus_id,
            version=configuration.version,
            sequence=(sequence or 0) + 1,
            **payload,
        )
    )


def current_configuration(
    db: Session, campus_id: UUID
) -> tuple[CampusCatalog, RoutingConfiguration]:
    snapshot = db.scalar(
        select(CampusPolicySnapshot)
        .where(CampusPolicySnapshot.campus_id == campus_id)
        .order_by(CampusPolicySnapshot.sequence.desc())
        .limit(1)
    )
    if snapshot is None:
        raise ServiceUnavailableError("The campus catalog has not been published.")
    return CampusCatalog.model_validate(snapshot.catalog), RoutingConfiguration.model_validate(
        snapshot.configuration
    )


def read_catalog(db: Session, campus_id: UUID, *, include_departments: bool) -> CatalogRead:
    catalog, config = current_configuration(db, campus_id)
    campus = next(item for item in catalog.campuses if item.id == campus_id)
    locations = [LocationOption(path=(campus_id,), label=campus.name)]
    for building in catalog.buildings:
        if building.campus_id != campus_id or not building.active:
            continue
        building_path = (campus_id, building.id)
        locations.append(LocationOption(path=building_path, label=building.name))
        for floor in catalog.floors:
            if floor.building_id != building.id or not floor.active:
                continue
            floor_path = (*building_path, floor.id)
            label = f"{building.name} / {floor.name}"
            locations.append(LocationOption(path=floor_path, label=label))
            locations.extend(
                LocationOption(path=(*floor_path, room.id), label=f"{label} / {room.name}")
                for room in catalog.rooms
                if room.floor_id == floor.id and room.active
            )
    categories = dict(ISSUE_LABELS)
    for policy in config.policies:
        categories.setdefault(policy.category, policy.category.replace("-", " ").capitalize())
    return CatalogRead(
        locations=tuple(locations),
        categories=categories,
        departments=tuple(
            DepartmentOption(id=item.id, name=item.name)
            for item in config.departments
            if include_departments and item.active and not item.is_triage
        ),
    )
