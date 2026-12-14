from typing import Literal

from fastapi import APIRouter, Depends, Request, Response, status

from app.core.database import DbSession
from app.core.errors import UnauthenticatedError
from app.core.rate_limit import RateLimit
from app.modules.auth import service
from app.modules.auth.cookies import (
    clear_auth_cookies,
    request_portal,
    session_token_for,
    set_auth_cookies,
)
from app.modules.auth.dependencies import CurrentUser
from app.modules.auth.schemas import AuthResponse, LoginRequest, RegisterRequest
from app.modules.campus_operations.schemas import Role
from app.modules.campus_operations.service import can_access_portal
from app.modules.users.schemas import UserRead

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(RateLimit("register", times=10, seconds=60))],
)
def register(data: RegisterRequest, request: Request, response: Response, db: DbSession):
    portal = request_portal(request)
    if portal not in (None, "student"):
        raise UnauthenticatedError("Registration is available in the student portal.")
    user = service.register_user(db, data)
    token = service.start_session(db, user, request.headers.get("user-agent"), portal=portal)
    set_auth_cookies(response, token, portal)
    return AuthResponse(user=UserRead.model_validate(user))


@router.post(
    "/login",
    response_model=AuthResponse,
    dependencies=[Depends(RateLimit("login", times=10, seconds=60))],
)
def login(data: LoginRequest, request: Request, response: Response, db: DbSession):
    portal = request_portal(request)
    if portal not in (None, "student"):
        raise UnauthenticatedError("Use your role-specific sign-in.")
    user = service.authenticate(db, data.email, data.password)
    token = service.start_session(db, user, request.headers.get("user-agent"), portal=portal)
    set_auth_cookies(response, token, portal)
    return AuthResponse(user=UserRead.model_validate(user))


@router.post(
    "/login/{portal}",
    response_model=AuthResponse,
    dependencies=[Depends(RateLimit("login", times=10, seconds=60))],
)
def portal_login(
    portal: Literal["admin", "staff"],
    data: LoginRequest,
    request: Request,
    response: Response,
    db: DbSession,
):
    user = service.authenticate(db, data.email, data.password)
    scope = request_portal(request)
    if scope not in (None, portal) or not can_access_portal(db, user.id, Role(portal)):
        raise UnauthenticatedError("This account is not authorized for this portal.")
    token = service.start_session(db, user, request.headers.get("user-agent"), portal=scope)
    set_auth_cookies(response, token, scope)
    return AuthResponse(user=UserRead.model_validate(user))


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response, db: DbSession) -> None:
    token = session_token_for(request)
    if token:
        service.end_session(db, token)
    clear_auth_cookies(response, request_portal(request))


@router.get("/me", response_model=AuthResponse)
def me(user: CurrentUser, request: Request, response: Response):
    # Re-issue the cookies so the CSRF cookie is always present for a logged-in user.
    token = session_token_for(request)
    if token is None:
        raise UnauthenticatedError("Please log in to continue.")
    set_auth_cookies(response, token, request_portal(request))
    return AuthResponse(user=UserRead.model_validate(user))
