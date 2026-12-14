"""Every module's router is registered here, under the /api/v1 prefix."""

import logging

from fastapi import APIRouter, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.database import DbSession
from app.modules.ai.router import router as ai_router
from app.modules.auth.router import router as auth_router
from app.modules.authorities.router import router as authorities_router
from app.modules.campus_operations.router import router as campus_operations_router
from app.modules.communications.router import router as communications_router
from app.modules.complaints.router import dashboard_router
from app.modules.complaints.router import router as complaints_router
from app.modules.department_portal.router import router as department_portal_router
from app.modules.evidence.router import router as evidence_router
from app.modules.locations.router import router as locations_router
from app.modules.monitoring.router import router as monitoring_router
from app.modules.notifications.router import router as notifications_router
from app.modules.resolutions.router import router as resolutions_router
from app.modules.users.router import router as users_router

api_router = APIRouter(prefix="/api/v1")
logger = logging.getLogger(__name__)


@api_router.get("/health", tags=["health"])
def health(db: DbSession, response: Response) -> dict[str, str]:
    response.headers["Cache-Control"] = "no-store"
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        logger.warning("API readiness check failed for PostgreSQL")
        response.status_code = 503
        return {"status": "degraded", "database": "error"}
    return {"status": "ok", "database": "ok"}


api_router.include_router(auth_router)
api_router.include_router(campus_operations_router)
api_router.include_router(users_router)
api_router.include_router(complaints_router)
api_router.include_router(evidence_router)
api_router.include_router(dashboard_router)
api_router.include_router(locations_router)
api_router.include_router(ai_router)
api_router.include_router(authorities_router)
api_router.include_router(communications_router)
api_router.include_router(department_portal_router)
api_router.include_router(monitoring_router)
api_router.include_router(resolutions_router)


api_router.include_router(notifications_router)
