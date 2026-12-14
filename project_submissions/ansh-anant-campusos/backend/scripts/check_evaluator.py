"""Verify evaluator roles and the synthetic repair timeline through an HTTP origin."""

import json
from argparse import ArgumentParser
from getpass import getpass
from http.cookiejar import CookieJar
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, Request, build_opener

_ROLES = (
    ("student", "student", "login"),
    ("department", "staff", "login/staff"),
    ("admin", "admin", "login/admin"),
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def check(origin: str, password: str) -> None:
    endpoint = urlsplit(origin)
    if (
        endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
        or endpoint.path not in ("", "/")
        or not endpoint.hostname
        or not (
            endpoint.scheme == "https"
            or (
                endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
    ):
        raise ValueError("Use an HTTPS origin or a local HTTP test origin.")
    base = origin.rstrip("/") + "/api/v1"
    opener = build_opener(_NoRedirect(), HTTPCookieProcessor(CookieJar()))

    def call(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(base + path, data, headers={"Content-Type": "application/json"})
        try:
            with opener.open(request, timeout=12) as response:
                return json.load(response)
        except HTTPError as exc:
            raise ValueError(f"{path.split('?')[0]} returned HTTP {exc.code}.") from None

    if call("/health") != {"status": "ok", "database": "ok"}:
        raise ValueError("API readiness check did not report a healthy database.")
    case_id = None
    for portal, role, login in _ROLES:
        scope = f"?campus_portal={role}"
        email = f"evaluator-{portal}@campusos.example"
        call(f"/auth/{login}{scope}", {"email": email, "password": password})
        if call("/auth/me" + scope)["user"]["email"] != email:
            raise ValueError(f"Unexpected identity in the {portal} portal.")
        workspaces = call("/campus" + scope)
        if len(workspaces) != 1 or workspaces[0]["role"] != role or not workspaces[0]["is_demo"]:
            raise ValueError(f"The {portal} account is outside its synthetic role scope.")
        incidents = f"/campus/{workspaces[0]['campus_id']}/incidents"
        resolved = [item for item in call(incidents + scope) if item["status"] == "resolved"]
        if len(resolved) != 1 or case_id not in (None, resolved[0]["id"]):
            raise ValueError(f"The {portal} portal did not see the shared resolved demo case.")
        case_id = resolved[0]["id"]
        events = call(f"{incidents}/{case_id}/events" + scope)
        if [event["action"] for event in reversed(events) if event["version"] > 1] != [
            "acknowledge",
            "start",
            "propose_completion",
            "verify",
        ]:
            raise ValueError(f"The {portal} portal did not show the expected repair history.")
        print(f"{portal}: login, role scope and repair timeline passed")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("origin", help="Public HTTPS origin or local HTTP origin")
    args = parser.parse_args()
    try:
        check(args.origin, getpass("Public evaluator password: "))
    except (ValueError, URLError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"Evaluator check failed: {exc}") from None


if __name__ == "__main__":
    main()
