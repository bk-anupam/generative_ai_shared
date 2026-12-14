"""Helpers for setting and clearing the session + CSRF cookies on a response."""

from typing import Literal, cast

from fastapi import Request, Response

from app.core.config import get_settings
from app.core.errors import UnauthenticatedError
from app.core.security import csrf_token_for

Portal = Literal["student", "staff", "admin"]


def request_portal(request: Request) -> Portal | None:
    value = request.query_params.get("campus_portal")
    if value is not None and value not in {"student", "staff", "admin"}:
        raise UnauthenticatedError("Unknown campus portal.")
    return cast("Portal | None", value)


def _cookie_name(name: str, portal: Portal | None) -> str:
    return f"{name}_{portal}" if portal else name


def session_token_for(request: Request) -> str | None:
    portal = request_portal(request)
    token = request.cookies.get(_cookie_name(get_settings().session_cookie_name, portal))
    if not token:
        return None
    if portal:
        return token if token.startswith(f"{portal}.") else None
    return token if "." not in token else None


def set_auth_cookies(response: Response, session_token: str, portal: Portal | None = None) -> None:
    settings = get_settings()
    max_age = settings.session_ttl_hours * 3600

    # HttpOnly: JavaScript can never read the session token.
    response.set_cookie(
        _cookie_name(settings.session_cookie_name, portal),
        session_token,
        max_age=max_age,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )
    # Readable by our frontend so it can echo it in the X-CSRF-Token header.
    response.set_cookie(
        _cookie_name(settings.csrf_cookie_name, portal),
        csrf_token_for(session_token),
        max_age=max_age,
        httponly=False,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def clear_auth_cookies(response: Response, portal: Portal | None = None) -> None:
    settings = get_settings()
    for name in (settings.session_cookie_name, settings.csrf_cookie_name):
        response.delete_cookie(
            _cookie_name(name, portal), path="/", secure=settings.cookie_secure, samesite="lax"
        )
