"""Synthetic CampusOS fixtures. Names and routing are proposed demo configuration."""

from uuid import NAMESPACE_URL, UUID, uuid5

from app.modules.campus.catalog import CampusCatalog
from app.modules.campus.contracts import (
    Building,
    Campus,
    CampusDepartment,
    CampusLocationRef,
    Floor,
    InfrastructureAsset,
    Room,
    University,
)
from app.modules.incidents.contracts import IssueCategory as Issue
from app.modules.routing.contracts import RoutingConfiguration, RoutingPolicy


def demo_id(name: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"https://campusos.example/demo/{name}")


UNIVERSITY = University(id=demo_id("university"), name="Synthetic Demo University")
NORTH = Campus(id=demo_id("north"), name="Demo North Campus", university_id=UNIVERSITY.id)
SOUTH = Campus(id=demo_id("south"), name="Demo South Campus", university_id=UNIVERSITY.id)


def _rooms(campus: Campus, slug: str, name: str) -> tuple[Building, Floor, Room, CampusLocationRef]:
    key = f"{campus.id}/{slug}"
    building = Building(id=demo_id(key), name=f"Demo {name}", campus_id=campus.id)
    floor = Floor(id=demo_id(f"{key}/floor"), name="Demo Floor 1", building_id=building.id)
    room = Room(id=demo_id(f"{key}/room"), name="Demo Room 101", floor_id=floor.id)
    return (
        building,
        floor,
        room,
        CampusLocationRef(
            campus_id=campus.id, building_id=building.id, floor_id=floor.id, room_id=room.id
        ),
    )


HOSTEL, HOSTEL_FLOOR, HOSTEL_ROOM, HOSTEL_LOCATION = _rooms(NORTH, "hostel", "Hostel")
ACADEMIC, ACADEMIC_FLOOR, ACADEMIC_ROOM, _ = _rooms(NORTH, "academic", "Academic Building")
LAB, LAB_FLOOR, LAB_ROOM, _ = _rooms(SOUTH, "lab", "Laboratory")
ACADEMIC_LOCATION = CampusLocationRef(campus_id=NORTH.id, building_id=ACADEMIC.id)
CHAIR = InfrastructureAsset(
    id=demo_id("chair"), name="Demo Chair", kind="chair", location=HOSTEL_LOCATION
)
ACCESS_POINT = InfrastructureAsset(
    id=demo_id("access-point"),
    name="Demo Access Point",
    kind="access-point",
    location=ACADEMIC_LOCATION,
)
CATALOG = CampusCatalog(
    universities=(UNIVERSITY,),
    campuses=(NORTH, SOUTH),
    buildings=(HOSTEL, ACADEMIC, LAB),
    floors=(HOSTEL_FLOOR, ACADEMIC_FLOOR, LAB_FLOOR),
    rooms=(HOSTEL_ROOM, ACADEMIC_ROOM, LAB_ROOM),
    assets=(CHAIR, ACCESS_POINT),
)


def _department(
    campus: Campus, slug: str, label: str, *categories: Issue, triage: bool = False
) -> CampusDepartment:
    return CampusDepartment(
        id=demo_id(f"{campus.id}/{slug}"),
        campus_id=campus.id,
        slug=slug,
        name=f"Demo {label}",
        responsibilities=frozenset(categories),
        is_demo=True,
        is_triage=triage,
    )


DEPARTMENTS = (
    _department(
        NORTH,
        "facilities",
        "Facilities Management",
        Issue.FURNITURE_DAMAGE,
        Issue.CLASSROOM_INFRASTRUCTURE,
        Issue.HVAC,
        Issue.ACCESSIBILITY,
    ),
    _department(NORTH, "electrical", "Electrical Services", Issue.ELECTRICAL),
    _department(NORTH, "it", "IT and Network Services", Issue.WIFI_NETWORK),
    _department(
        NORTH, "hostel", "Hostel Administration", Issue.MISSING_FURNITURE, Issue.HOSTEL_MAINTENANCE
    ),
    _department(NORTH, "plumbing", "Plumbing and Water Services", Issue.PLUMBING_WATER),
    _department(NORTH, "housekeeping", "Housekeeping", Issue.HOUSEKEEPING),
    _department(NORTH, "security", "Campus Security", Issue.SECURITY),
    _department(SOUTH, "labs", "Laboratory Administration", Issue.LAB_EQUIPMENT),
    _department(NORTH, "transport", "Transport Services", Issue.TRANSPORT),
    _department(NORTH, "dining", "Dining Services", Issue.DINING_SANITATION),
    _department(NORTH, "triage", "Central Triage", triage=True),
    _department(SOUTH, "it", "IT and Network Services", Issue.WIFI_NETWORK),
    _department(SOUTH, "triage", "Central Triage", triage=True),
)

ROUTING = RoutingConfiguration(
    version="demo-v1",
    departments=DEPARTMENTS,
    policies=tuple(
        RoutingPolicy(
            id=demo_id(f"{department.id}/{category}"),
            department_id=department.id,
            category=category,
            scope=CampusLocationRef(campus_id=department.campus_id),
        )
        for department in DEPARTMENTS
        for category in sorted(department.responsibilities)
    ),
)
