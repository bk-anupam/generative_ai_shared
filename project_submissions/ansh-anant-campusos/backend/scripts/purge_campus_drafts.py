"""Remove only expired student-owned CampusOS drafts."""

from app.core.database import SessionLocal
from app.modules.campus_operations.drafts import purge_expired

if __name__ == "__main__":
    with SessionLocal() as session:
        purge_expired(session)
