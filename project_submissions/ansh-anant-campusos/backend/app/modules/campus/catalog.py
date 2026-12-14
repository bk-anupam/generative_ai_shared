from collections.abc import Iterable
from enum import StrEnum
from typing import Self, TypeVar
from uuid import UUID

from pydantic import model_validator

from app.modules.campus.contracts import (
    Building,
    Campus,
    CampusLocationRef,
    CatalogEntry,
    DomainContract,
    Floor,
    InfrastructureAsset,
    Room,
    University,
)


class LocationIssue(StrEnum):
    UNKNOWN_LOCATION = "UNKNOWN_LOCATION"
    INACTIVE_LOCATION = "INACTIVE_LOCATION"
    INVALID_HIERARCHY = "INVALID_HIERARCHY"
    CROSS_CAMPUS_LOCATION = "CROSS_CAMPUS_LOCATION"
    UNKNOWN_ASSET = "UNKNOWN_ASSET"
    INACTIVE_ASSET = "INACTIVE_ASSET"
    ASSET_LOCATION_MISMATCH = "ASSET_LOCATION_MISMATCH"


LOCATION_EXPLANATIONS: dict[LocationIssue, str] = {
    LocationIssue.UNKNOWN_LOCATION: "A referenced university or location is unknown.",
    LocationIssue.INACTIVE_LOCATION: "A referenced university or location is inactive.",
    LocationIssue.INVALID_HIERARCHY: "A location does not belong to its supplied parent.",
    LocationIssue.CROSS_CAMPUS_LOCATION: "The building belongs to another campus.",
    LocationIssue.UNKNOWN_ASSET: "The referenced asset is unknown.",
    LocationIssue.INACTIVE_ASSET: "The referenced asset is inactive.",
    LocationIssue.ASSET_LOCATION_MISMATCH: "The asset is registered at a different location.",
}


class LocationValidationError(ValueError):
    def __init__(self, issue: LocationIssue) -> None:
        self.issue = issue
        super().__init__(LOCATION_EXPLANATIONS[issue])


class CampusCatalog(DomainContract):
    universities: tuple[University, ...] = ()
    campuses: tuple[Campus, ...] = ()
    buildings: tuple[Building, ...] = ()
    floors: tuple[Floor, ...] = ()
    rooms: tuple[Room, ...] = ()
    assets: tuple[InfrastructureAsset, ...] = ()

    @model_validator(mode="after")
    def validate_unique_ids(self) -> Self:
        for records in (
            self.universities,
            self.campuses,
            self.buildings,
            self.floors,
            self.rooms,
            self.assets,
        ):
            if len({entry.id for entry in records}) != len(records):
                raise ValueError("Duplicate ID within a campus catalog entity type.")
        return self

    def resolve(
        self, location: CampusLocationRef, asset_id: UUID | None = None
    ) -> InfrastructureAsset | None:
        """Validate the full submitted path and return its explicitly selected asset."""
        campus = _require_active(self.campuses, location.campus_id)
        _require_active(self.universities, campus.university_id)
        if location.building_id is not None:
            building = _require_active(self.buildings, location.building_id)
            if building.campus_id != campus.id:
                raise LocationValidationError(LocationIssue.CROSS_CAMPUS_LOCATION)
        if location.floor_id is not None:
            floor = _require_active(self.floors, location.floor_id)
            if floor.building_id != location.building_id:
                raise LocationValidationError(LocationIssue.INVALID_HIERARCHY)
        if location.room_id is not None:
            room = _require_active(self.rooms, location.room_id)
            if room.floor_id != location.floor_id:
                raise LocationValidationError(LocationIssue.INVALID_HIERARCHY)
        if asset_id is None:
            return None
        asset = next((entry for entry in self.assets if entry.id == asset_id), None)
        if asset is None:
            raise LocationValidationError(LocationIssue.UNKNOWN_ASSET)
        if not asset.active:
            raise LocationValidationError(LocationIssue.INACTIVE_ASSET)
        if asset.location != location:
            raise LocationValidationError(LocationIssue.ASSET_LOCATION_MISMATCH)
        return asset


Entry = TypeVar("Entry", bound=CatalogEntry)


def _require_active(records: Iterable[Entry], identifier: UUID) -> Entry:
    record = next((entry for entry in records if entry.id == identifier), None)
    if record is None:
        raise LocationValidationError(LocationIssue.UNKNOWN_LOCATION)
    if not record.active:
        raise LocationValidationError(LocationIssue.INACTIVE_LOCATION)
    return record
