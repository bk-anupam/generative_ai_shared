"""Set up synthetic CampusOS accounts on the local development database."""

from argparse import ArgumentParser
from getpass import getpass
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import make_url, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.core.security import hash_password
from app.modules.auth.schemas import RegisterRequest
from app.modules.auth.service import EVALUATOR_ACCOUNTS
from app.modules.campus_operations import knowledge, service
from app.modules.campus_operations.configuration import publish
from app.modules.campus_operations.models import (
    CampusKnowledgeDocument,
    CampusMembership,
    CampusSite,
)
from app.modules.campus_operations.schemas import Action, SubmitIncident, TransitionCommand
from app.modules.routing.contracts import RoutingConfiguration
from app.modules.users.models import User
from scripts.campus_demo_data import CATALOG, HOSTEL_LOCATION, NORTH, ROUTING, SOUTH

DEMO_ACCOUNTS = (
    ("student", NORTH.id, None, "student"),
    ("facilities", NORTH.id, "facilities", "staff"),
    ("network", NORTH.id, "it", "staff"),
    ("admin", NORTH.id, None, "admin"),
    ("south-student", SOUTH.id, None, "student"),
)


def seed_campus(db: Session, password: str, *, evaluator: bool = False) -> None:
    for campus in (NORTH, SOUTH):
        site = db.get(CampusSite, campus.id)
        if site is None:
            db.add(CampusSite(id=campus.id, name=campus.name, is_demo=True))
        elif not site.is_demo:
            raise ValueError("Demo campus ID is already in use.")
        db.flush()
        publish(
            db,
            campus.id,
            CATALOG,
            RoutingConfiguration(
                version=ROUTING.version,
                departments=tuple(
                    item for item in ROUTING.departments if item.campus_id == campus.id
                ),
                policies=tuple(
                    item for item in ROUTING.policies if item.scope.campus_id == campus.id
                ),
            ),
        )
    db.flush()
    accounts = (
        tuple(
            (email.split("@", 1)[0], NORTH.id, "facilities" if role == "staff" else None, role)
            for email, role in EVALUATOR_ACCOUNTS.items()
        )
        if evaluator
        else DEMO_ACCOUNTS
    )
    for username, campus_id, slug, role in accounts:
        email = f"{username}@campusos.example"
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            data = RegisterRequest(name=f"Demo {username}", email=email, password=password)
            user = User(
                name=data.name, email=data.email, password_hash=hash_password(data.password)
            )
            db.add(user)
            db.flush()
        else:
            if db.get(CampusMembership, (campus_id, user.id)) is None:
                raise ValueError("A demo email is already in use without its demo membership.")
            continue
        department_id = next(
            (
                item.id
                for item in ROUTING.departments
                if item.campus_id == campus_id and item.slug == slug
            ),
            None,
        )
        db.add(
            CampusMembership(
                campus_id=campus_id,
                user_id=user.id,
                department_id=department_id,
                role=role,
                active=True,
            )
        )
    db.commit()

    subject = "Demo guidance for furniture and network issues"
    if (
        db.scalar(
            select(CampusKnowledgeDocument.id)
            .where(
                CampusKnowledgeDocument.campus_id == NORTH.id,
                CampusKnowledgeDocument.title == subject,
            )
            .limit(1)
        )
        is None
    ):
        admin_email = "evaluator-admin@campusos.example" if evaluator else "admin@campusos.example"
        publisher = db.scalar(select(User).where(User.email == admin_email))
        assert publisher is not None
        knowledge.publish(
            db,
            NORTH.id,
            publisher.id,
            knowledge.DocumentInput(
                title=subject,
                body=(
                    "Synthetic guidance for Demo North Campus only. Broken chairs "
                    "should be inspected by Demo Facilities Management. For Wi-Fi outages, state "
                    "the hostel and which devices are affected for Demo IT and Network Services."
                ),
            ),
        )


def seed_evaluator(db: Session) -> None:
    if db.scalar(
        select(User.id).where(User.email.not_in(EVALUATOR_ACCOUNTS)).limit(1)
    ) or db.scalar(select(CampusSite.id).where(CampusSite.is_demo.is_(False)).limit(1)):
        raise ValueError("Evaluator seeding requires a dedicated synthetic database.")
    seed_campus(db, "CampusOS-Evaluator-2026!", evaluator=True)
    student = db.scalar(select(User).where(User.email == "evaluator-student@campusos.example"))
    assert student is not None
    service.submit(
        db,
        NORTH.id,
        student.id,
        SubmitIncident(
            request_id=uuid5(NAMESPACE_URL, "campusos.example/evaluator/demo-chair"),
            category="furniture-damage",
            description="Synthetic evaluator example: the seat of a demo hostel chair is cracked.",
            location=HOSTEL_LOCATION,
        ),
    )
    staff = db.scalar(select(User).where(User.email == "evaluator-department@campusos.example"))
    assert staff is not None
    completed = service.submit(
        db,
        NORTH.id,
        student.id,
        SubmitIncident(
            request_id=uuid5(NAMESPACE_URL, "campusos.example/evaluator/resolved-chair"),
            category="furniture-damage",
            description="Synthetic evaluator example: a loose chair leg was reported for repair.",
            location=HOSTEL_LOCATION,
        ),
    )
    progression = (
        ("assigned", staff.id, Action.ACKNOWLEDGE, None),
        ("acknowledged", staff.id, Action.START, None),
        ("in_progress", staff.id, Action.PROPOSE_COMPLETION, "Demo: refitted the chair leg."),
        ("completion_proposed", student.id, Action.VERIFY, "Demo: the chair is stable."),
    )
    for status, actor, action, note in progression:
        if completed.work_status == status:
            completed = service.transition(
                db,
                NORTH.id,
                actor,
                completed.id,
                TransitionCommand(action=action, version=completed.version, note=note),
            )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    url = make_url(settings.database_url)
    if args.evaluator:
        if (
            not settings.evaluator_demo
            or url.database != "campusos_evaluator"
            or settings.allow_real_submissions
        ):
            raise SystemExit("Evaluator seeding requires EVALUATOR_DEMO and campusos_evaluator.")
        with SessionLocal() as db:
            seed_evaluator(db)
        print("Read-only evaluator accounts and two example incidents are available.")
        return
    if (
        settings.app_env != "development"
        or not settings.enable_simulation
        or url.host not in {"localhost", "127.0.0.1", "::1"}
    ):
        raise SystemExit("Demo seeding requires simulation-enabled local development.")
    password = getpass("Password for new demo accounts: ")
    with SessionLocal() as db:
        seed_campus(db, password)
    print("CampusOS demo accounts and policies are available. Existing passwords were preserved.")


if __name__ == "__main__":
    main()
