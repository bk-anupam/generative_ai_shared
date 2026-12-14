from typing import Annotated, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StrictInt, StringConstraints, model_validator

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$", max_length=64)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class DomainContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class CatalogEntry(DomainContract):
    id: UUID
    name: Name
    active: bool = True


class University(CatalogEntry):
    pass


class Campus(CatalogEntry):
    university_id: UUID


class Building(CatalogEntry):
    campus_id: UUID


class Floor(CatalogEntry):
    building_id: UUID


class Room(CatalogEntry):
    floor_id: UUID


class CampusLocationRef(DomainContract):
    campus_id: UUID
    building_id: UUID | None = None
    floor_id: UUID | None = None
    room_id: UUID | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        if self.floor_id is not None and self.building_id is None:
            raise ValueError("A floor requires its building.")
        if self.room_id is not None and self.floor_id is None:
            raise ValueError("A room requires its floor.")
        return self

    @property
    def path(self) -> tuple[UUID, ...]:
        return tuple(
            item
            for item in (self.campus_id, self.building_id, self.floor_id, self.room_id)
            if item is not None
        )

    def covers(self, location: "CampusLocationRef") -> bool:
        path = self.path
        return location.path[: len(path)] == path


class InfrastructureAsset(CatalogEntry):
    location: CampusLocationRef
    kind: Slug


class CampusDepartment(CatalogEntry):
    campus_id: UUID
    slug: Slug
    responsibilities: frozenset[Slug] = frozenset()
    coverage: tuple[CampusLocationRef, ...] = ()
    routing_priority: StrictInt = 0
    is_triage: bool = False
    is_demo: bool = False

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        if any(scope.campus_id != self.campus_id for scope in self.coverage):
            raise ValueError("Department coverage must be within its campus.")
        return self
