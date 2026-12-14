import hashlib
import json
from uuid import uuid4

import pytest

from app.integrations.ai_providers.base import AIProviderError, AIResult, ImagePart
from app.integrations.ai_providers.factory import get_ai_provider
from app.modules.campus_operations.configuration import validate_publication
from app.modules.routing.contracts import RoutingConfiguration
from scripts.campus_demo_data import CATALOG, HOSTEL_LOCATION, NORTH, ROUTING, SOUTH
from scripts.seed_campus import seed_campus, seed_evaluator
from tests.conftest import csrf_headers, make_image, register

DEMO_PASSWORD = "FixturePassword123"


def _login(client, username):
    response = client.post(
        "/api/v1/auth/login",
        json={"email": f"{username}@campusos.example", "password": DEMO_PASSWORD},
    )
    assert response.status_code == 200, response.text


def _submit(client, **updates):
    payload = {
        "request_id": str(uuid4()),
        "description": "Broken chair",
        "category": "furniture-damage",
        "location": HOSTEL_LOCATION.model_dump(mode="json"),
    } | updates
    return client.post(
        f"/api/v1/campus/{NORTH.id}/incidents", json=payload, headers=csrf_headers(client)
    )


def _transition(client, url, version, action, **updates):
    return client.post(
        f"{url}/transitions",
        json={"version": version, "action": action, **updates},
        headers=csrf_headers(client),
    )


def test_configuration_rejects_foreign_department_and_mismatched_policy():
    with pytest.raises(ValueError, match="another campus"):
        validate_publication(NORTH.id, CATALOG, ROUTING)
    north = tuple(item for item in ROUTING.departments if item.campus_id == NORTH.id)
    foreign_policy = next(item for item in ROUTING.policies if item.scope.campus_id == SOUTH.id)
    with pytest.raises(ValueError, match="its own campus"):
        validate_publication(
            NORTH.id,
            CATALOG,
            RoutingConfiguration(
                version="invalid-v1", departments=north, policies=(foreign_policy,)
            ),
        )


def test_work_order_lifecycle_isolated_by_campus_department_and_role(client, db):
    seed_campus(db, DEMO_PASSWORD)
    seed_campus(db, "DifferentPassword123")
    _login(client, "student")
    request_id = str(uuid4())
    response = _submit(client, request_id=request_id)
    assert response.status_code == 201, response.text
    ticket = response.json()
    assert ticket["work_status"] == "assigned"
    assert ticket["winning_policy_ids"]
    assert _submit(client, request_id=request_id).json()["id"] == ticket["id"]
    assert _submit(client, request_id=request_id, description="Different").status_code == 409
    url = f"/api/v1/campus/{NORTH.id}/incidents/{ticket['id']}"
    assert _transition(client, url, 1, "acknowledge").status_code == 404

    image = make_image(with_gps_exif=True)
    photo = client.post(
        f"{url}/evidence",
        files={"file": ("chair.jpg", image, "image/jpeg")},
        headers=csrf_headers(client),
    )
    assert photo.status_code == 201, photo.text
    photo_url = f"{url}/evidence/{photo.json()['id']}"
    assert client.get(photo_url).status_code == 200

    _login(client, "south-student")
    assert client.get(url).status_code == 404
    assert client.get(photo_url).status_code == 404
    _login(client, "network")
    assert client.get(url).status_code == 404
    assert client.get(photo_url).status_code == 404
    _login(client, "facilities")
    assert client.get(photo_url).status_code == 200
    assert _transition(client, url, 1, "start").status_code == 409
    assert _transition(client, url, 1, "acknowledge").status_code == 200
    assert _transition(client, url, 1, "start").status_code == 409
    assert _transition(client, url, 2, "start").status_code == 200
    assert (
        _transition(client, url, 3, "propose_completion", note="Chair replaced").json()["status"]
        == "awaiting_verification"
    )
    assert client.post(f"{url}/repair-advice", headers=csrf_headers(client)).status_code == 404
    assert _transition(client, url, 4, "verify").status_code == 404
    _login(client, "student")
    assert client.post(f"{url}/repair-advice", headers=csrf_headers(client)).status_code == 409
    assert client.get(url).json()["status"] == "awaiting_verification"
    assert (
        _transition(client, url, 4, "dispute", note="Seat remains loose").json()["status"]
        == "reopened"
    )
    _login(client, "facilities")
    assert _transition(client, url, 5, "acknowledge").status_code == 200
    assert _transition(client, url, 6, "start").status_code == 200
    assert (
        _transition(client, url, 7, "propose_completion", note="Repaired seat").status_code == 200
    )
    _login(client, "student")
    assert _transition(client, url, 8, "verify").json()["status"] == "resolved"
    assert len(client.get(f"{url}/events").json()) == 9


def test_admin_can_assign_triage_to_active_department_in_same_campus(client, db):
    seed_campus(db, DEMO_PASSWORD)
    assert client.get("/api/v1/campus").status_code == 401
    _login(client, "student")
    response = _submit(client, category="other")
    assert response.status_code == 201, response.text
    ticket = response.json()
    assert ticket["status"] == "triage"
    assert ticket["department_id"] is None
    endpoint = f"/api/v1/campus/{NORTH.id}"
    assert client.get(f"{endpoint}/catalog").json()["departments"] == []
    _login(client, "admin")
    url = f"{endpoint}/incidents/{ticket['id']}"
    foreign = next(item for item in ROUTING.departments if item.campus_id == SOUTH.id)
    assert _transition(client, url, 1, "assign", department_id=str(foreign.id)).status_code == 404
    local = client.get(f"{endpoint}/catalog").json()["departments"][0]["id"]
    assert _transition(client, url, 1, "assign", department_id=local).json()["status"] == "assigned"


def test_notice_reads_are_idempotent_scoped_and_honor_preferences(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    ticket = _submit(client).json()
    path = f"/api/v1/campus/{NORTH.id}/notifications"
    notice = client.get(path).json()[0]
    assert notice["incident_id"] == ticket["id"] and not notice["is_read"]
    assert client.post(f"{path}/mark-read").status_code == 403
    for _ in range(2):
        response = client.post(
            f"{path}/mark-read", params={"event_id": notice["id"]}, headers=csrf_headers(client)
        )
        assert response.status_code == 204, response.text
    assert client.get(path).json()[0]["is_read"]

    _login(client, "network")
    assert client.get(path).json() == []

    assert (
        client.post(
            f"{path}/mark-read", params={"event_id": notice["id"]}, headers=csrf_headers(client)
        ).status_code
        == 404
    )
    _login(client, "facilities")
    assert not client.get(path).json()[0]["is_read"]
    assert client.post(f"{path}/mark-read", headers=csrf_headers(client)).status_code == 204
    assert client.get(path).json()[0]["is_read"]
    assert (
        client.put(
            "/api/v1/users/me/settings",
            json={"notification_preferences": {"status_changes": False}, "privacy_settings": {}},
            headers=csrf_headers(client),
        ).status_code
        == 200
    )
    assert client.get(path).json() == []


def test_perception_is_advisory_and_history_is_admin_scoped(client, db):
    class LocalTestProvider:
        name = "ollama"
        model = "fixture"
        is_mock = False
        fails = False

        def generate_structured(self, *, content, output_schema, **_):
            if self.fails:
                raise AIProviderError("Model unavailable", code="TIMEOUT")
            assert any(isinstance(part, ImagePart) for part in content)
            output = output_schema(category="furniture-damage", observation="A broken chair.")
            return AIResult(
                output=output, model=self.model, provider=self.name, is_mock=False, latency_ms=1
            )

    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    path = f"/api/v1/campus/{NORTH.id}"
    provider = LocalTestProvider()
    client.app.dependency_overrides[get_ai_provider] = lambda: provider
    photo = make_image(with_gps_exif=True)

    def analyze_photo():
        return client.post(
            f"{path}/analysis",
            files={"file": ("chair.jpg", photo, "image/jpeg")},
            headers=csrf_headers(client),
        )

    result = analyze_photo()
    assert result.status_code == 200, result.text
    assert result.json()["suggestion"]["category"] == "furniture-damage"
    assert client.get(f"{path}/incidents").json() == []
    assert client.get(f"{path}/agent-runs").status_code == 404
    provider.fails = True
    assert analyze_photo().json()["run_id"] == result.json()["run_id"]
    assert client.get(f"{path}/analysis-health").json()["status"] == "unavailable"
    failure = client.post(
        f"{path}/analysis",
        data={"description": "Wi-Fi does not work"},
        headers=csrf_headers(client),
    )
    assert failure.status_code == 503
    _login(client, "admin")
    runs = client.get(f"{path}/agent-runs").json()
    assert {run["status"] for run in runs} == {"succeeded", "failed"}
    assert {run["error_code"] for run in runs} == {None, "TIMEOUT"}
    assert all("result" not in run for run in runs)
    assert client.get(f"/api/v1/campus/{SOUTH.id}/agent-runs").status_code == 404


def test_public_account_can_enroll_only_as_student(client, db, monkeypatch):
    from app.core.config import get_settings

    seed_campus(db, DEMO_PASSWORD)
    monkeypatch.setattr(get_settings(), "enable_simulation", True)
    assert register(client).status_code == 201
    assert client.get("/api/v1/campus").json() == []
    endpoint = "/api/v1/campus/enroll-student"
    assert client.post(endpoint).status_code == 403
    first = client.post(endpoint, headers=csrf_headers(client))
    assert first.status_code == 200, first.text
    assert [item["role"] for item in first.json()] == ["student"]
    assert first.json() == client.post(endpoint, headers=csrf_headers(client)).json()
    assert _submit(client).status_code == 201
    assert client.get(f"/api/v1/campus/{NORTH.id}/agent-runs").status_code == 404


def test_review_duplicate_suggestions_only_show_own_matching_open_reports(client, db, monkeypatch):
    from app.core.config import get_settings

    seed_campus(db, DEMO_PASSWORD)
    monkeypatch.setattr(get_settings(), "enable_simulation", True)
    _login(client, "student")
    description = "Broken wooden chair with cracked seat"
    foreign = _submit(client, description=description)
    assert foreign.status_code == 201
    assert register(client).status_code == 201
    assert (
        client.post("/api/v1/campus/enroll-student", headers=csrf_headers(client)).status_code
        == 200
    )
    own = _submit(client, description=description)
    assert own.status_code == 201
    assert _submit(client, description="Table leg missing a bolt").status_code == 201
    endpoint = f"/api/v1/campus/{NORTH.id}/review-insights"
    report = {
        "description": "Cracked seat on broken wooden chair",
        "category": "furniture-damage",
        "location": HOSTEL_LOCATION.model_dump(mode="json"),
    }
    response = client.post(endpoint, json=report, headers=csrf_headers(client))
    assert response.status_code == 200, response.text
    assert [match["id"] for match in response.json()["possible_duplicates"]] == [own.json()["id"]]


def test_restricted_login_requires_preassigned_role(client, db):
    seed_campus(db, DEMO_PASSWORD)
    for portal, account in (
        ("admin", "student"),
        ("staff", "student"),
        ("admin", "facilities"),
        ("staff", "admin"),
    ):
        response = client.post(
            f"/api/v1/auth/login/{portal}",
            json={"email": f"{account}@campusos.example", "password": DEMO_PASSWORD},
        )
        assert response.status_code == 401, response.text
        assert "set-cookie" not in response.headers
    for portal, account in (("admin", "admin"), ("staff", "facilities")):
        response = client.post(
            f"/api/v1/auth/login/{portal}",
            json={"email": f"{account}@campusos.example", "password": DEMO_PASSWORD},
        )
        assert response.status_code == 200, response.text
        assert "set-cookie" in response.headers


def test_confirmed_report_binds_recipient_and_photo_and_is_idempotent(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    base = f"/api/v1/campus/{NORTH.id}"
    report = {
        "request_id": str(uuid4()),
        "description": "Broken chair",
        "category": "furniture-damage",
        "location": HOSTEL_LOCATION.model_dump(mode="json"),
    }
    preview = client.post(
        f"{base}/routing-preview",
        json={key: value for key, value in report.items() if key != "request_id"},
        headers=csrf_headers(client),
    ).json()
    photo = make_image()
    approval = {
        "subject": "Repair the chair",
        "body": "Please inspect and repair the chair at the confirmed location.",
        "policy_version": preview["policy_version"],
        "department_id": preview["recommended_department"]["id"],
        "evidence_sha256": [hashlib.sha256(photo).hexdigest()],
    }
    report["approved_complaint"] = approval

    def send(image):
        return client.post(
            f"{base}/confirmed-incidents",
            data={"report": json.dumps(report)},
            files={"files": ("chair.jpg", image, "image/jpeg")},
            headers=csrf_headers(client),
        )

    assert send(photo + b"changed").status_code == 422
    response = send(photo)
    assert response.status_code == 201, response.text
    ticket = response.json()
    assert ticket["approved_complaint"]["subject"] == approval["subject"]
    assert send(photo).json()["id"] == ticket["id"]
    assert len(client.get(f"{base}/incidents/{ticket['id']}/evidence").json()) == 1
    approval["body"] += " Additional details."
    assert send(photo).status_code == 409
    _login(client, "facilities")
    assert client.get(f"{base}/incidents/{ticket['id']}").json()["approved_complaint"]


def test_private_draft_restores_validated_evidence_and_requires_ownership(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    base = f"/api/v1/campus/{NORTH.id}/report-draft"
    original = make_image(with_gps_exif=True)
    response = client.put(
        base,
        data={"state": json.dumps({"description": "Broken chair"})},
        files={"files": ("chair.jpg", original, "image/jpeg")},
        headers=csrf_headers(client),
    )
    assert response.status_code == 200, response.text
    draft = response.json()
    assert client.get(base).json() == draft
    assert draft["fields"]["description"] == "Broken chair"
    photo = f"{base}/{draft['id']}/evidence/0"
    assert client.get(photo).content != original
    assert client.get(photo).headers["cache-control"] == "private, no-store"
    assert client.get(f"{base}/{draft['id']}/evidence/1").status_code == 404
    _login(client, "facilities")
    assert client.get(base).status_code == 404
    assert client.get(photo).status_code == 404
    _login(client, "south-student")
    assert client.get(photo).status_code == 404
    _login(client, "student")
    assert (
        client.delete(
            f"{base}/{draft['id']}",
            params={"updated_at": draft["updated_at"]},
            headers=csrf_headers(client),
        ).status_code
        == 204
    )
    assert client.get(base).json() is None


def test_explorer_aggregates_catalog_locations_with_admin_scope(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    assert _submit(client).status_code == 201
    base = f"/api/v1/campus/{NORTH.id}/explorer"
    assert client.get(base).status_code == 404
    _login(client, "admin")
    assert client.get(base).json()["categories"] == {"Furniture damage": 1}
    assert client.get(base, params={"location_id": HOSTEL_LOCATION.path[-1]}).json()[
        "statuses"
    ] == {"assigned": 1}
    assert client.get(base, params={"location_id": SOUTH.id}).status_code == 404
    assert client.get(f"/api/v1/campus/{SOUTH.id}/explorer").status_code == 404


def test_evaluator_portals_share_only_synthetic_read_only_incident(client, db, monkeypatch):
    from app.core.config import get_settings
    from app.modules.auth.service import EVALUATOR_ACCOUNTS

    monkeypatch.setattr(get_settings(), "evaluator_demo", True)
    seed_evaluator(db)
    seed_evaluator(db)
    for email, role in EVALUATOR_ACCOUNTS.items():
        params = {"campus_portal": role}
        suffix = "" if role == "student" else f"/{role}"
        response = client.post(
            f"/api/v1/auth/login{suffix}",
            params=params,
            json={"email": email, "password": "CampusOS-Evaluator-2026!"},
        )
        assert response.status_code == 200, response.text
        workspace = client.get("/api/v1/campus", params=params).json()
        assert [(entry["campus_id"], entry["role"]) for entry in workspace] == [
            (str(NORTH.id), role)
        ]
        path = f"/api/v1/campus/{NORTH.id}/incidents"
        incidents = client.get(path, params=params).json()
        assert {incident["status"] for incident in incidents} == {"assigned", "resolved"}
        assert all(
            item["description"].startswith("Synthetic evaluator example") for item in incidents
        )
        resolved = next(item for item in incidents if item["status"] == "resolved")
        events = client.get(f"{path}/{resolved['id']}/events", params=params).json()
        assert [event["action"] for event in reversed(events) if event["version"] > 1] == [
            "acknowledge",
            "start",
            "propose_completion",
            "verify",
        ]
        assert client.get(f"/api/v1/campus/{SOUTH.id}/incidents", params=params).status_code == 404
        blocked = client.patch(
            "/api/v1/users/me",
            params=params,
            json={"name": "Modified name"},
            headers={"X-CSRF-Token": client.cookies[f"cp_csrf_{role}"]},
        )
        assert blocked.status_code == 403
        assert blocked.json()["error"]["code"] == "EVALUATOR_READ_ONLY"
    assert register(client).status_code == 403
    blocked = client.post(
        f"/api/v1/campus/{NORTH.id}/knowledge/documents",
        params={"campus_portal": "admin"},
        json={"title": "Demo policy", "body": "A synthetic test of the administrator write guard."},
        headers={"X-CSRF-Token": client.cookies["cp_csrf_admin"]},
    )
    assert blocked.status_code == 403
    assert blocked.json()["error"]["code"] == "EVALUATOR_READ_ONLY"


def test_student_staff_and_admin_sessions_and_csrf_are_independent(client, db):
    seed_campus(db, DEMO_PASSWORD)
    accounts = {
        "student": ("student", ""),
        "staff": ("facilities", "/staff"),
        "admin": ("admin", "/admin"),
    }
    for role, (name, path) in accounts.items():
        response = client.post(
            f"/api/v1/auth/login{path}",
            params={"campus_portal": role},
            json={"email": f"{name}@campusos.example", "password": DEMO_PASSWORD},
        )
        assert response.status_code == 200, response.text
    for role, (name, _) in accounts.items():
        response = client.get("/api/v1/auth/me", params={"campus_portal": role})
        assert response.json()["user"]["email"] == f"{name}@campusos.example"
        workspaces = client.get("/api/v1/campus", params={"campus_portal": role}).json()
        assert {item["role"] for item in workspaces} == {role}
    staff = {"campus_portal": "staff"}
    assert (
        client.post(
            "/api/v1/auth/logout",
            params=staff,
            headers={"X-CSRF-Token": client.cookies["cp_csrf_student"]},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/auth/logout",
            params=staff,
            headers={"X-CSRF-Token": client.cookies["cp_csrf_staff"]},
        ).status_code
        == 204
    )
    assert client.get("/api/v1/auth/me", params=staff).status_code == 401
    for role in ("student", "admin"):
        assert client.get("/api/v1/auth/me", params={"campus_portal": role}).status_code == 200


def test_draft_queue_survives_session_reload_and_finishes_with_manual_fallback(client, db):
    from datetime import datetime, timedelta
    from uuid import UUID

    from sqlalchemy.orm.attributes import flag_modified

    from app.common.time import utc_now
    from app.integrations.ai_providers.mock_provider import MockAIProvider
    from app.modules.campus_operations.drafts import run_next_analysis
    from app.modules.campus_operations.models import CampusReportDraft

    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    base = f"/api/v1/campus/{NORTH.id}/report-draft"
    saved = client.put(
        base,
        data={"state": json.dumps({"description": "Hostel Wi-Fi is down"})},
        headers=csrf_headers(client),
    ).json()
    endpoint = f"{base}/{saved['id']}/analysis-jobs"
    assert (
        client.post(
            endpoint, params={"updated_at": saved["updated_at"]}, headers=csrf_headers(client)
        ).status_code
        == 202
    )
    first = client.get(base).json()
    assert first["job"]["status"] == "queued"
    duplicate = client.post(
        endpoint, params={"updated_at": saved["updated_at"]}, headers=csrf_headers(client)
    ).json()
    assert duplicate["id"] == first["job"]["id"]
    draft = db.get(CampusReportDraft, UUID(saved["id"]))
    assert draft is not None
    draft.state = {
        **draft.state,
        "job": {
            **first["job"],
            "status": "running",
            "attempts": 1,
            "available_at": (utc_now() - timedelta(seconds=2)).isoformat(),
        },
    }
    draft.updated_at = datetime.fromisoformat(saved["updated_at"])
    flag_modified(draft, "updated_at")
    db.commit()
    assert run_next_analysis(db, MockAIProvider())
    finished = client.get(base).json()
    assert finished["job"]["status"] == "failed"
    assert finished["job"]["attempts"] == 2
    assert finished["updated_at"] == saved["updated_at"]
    _login(client, "facilities")
    assert client.delete(endpoint, headers=csrf_headers(client)).status_code == 404


def test_knowledge_versions_search_and_authorization(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    base = f"/api/v1/campus/{NORTH.id}/knowledge"
    data = {
        "title": "Fixture chair repair",
        "body": "Report a broken chair to Facilities staff for an inspection.",
    }
    assert (
        client.post(f"{base}/documents", json=data, headers=csrf_headers(client)).status_code == 404
    )
    _login(client, "admin")
    first = client.post(f"{base}/documents", json=data, headers=csrf_headers(client))
    assert first.status_code == 201, first.text
    second = client.post(f"{base}/documents", json=data, headers=csrf_headers(client)).json()
    assert second["version"] == 2
    assert [
        item["version"]
        for item in client.get(base, params={"q": "chair"}).json()
        if item["title"] == data["title"]
    ] == [2]
    _login(client, "south-student")
    assert client.get(base, params={"q": "chair"}).status_code == 404
    _login(client, "admin")
    assert (
        client.delete(f"{base}/documents/{second['id']}", headers=csrf_headers(client)).status_code
        == 204
    )
    assert not any(
        item["title"] == data["title"] for item in client.get(base, params={"q": "chair"}).json()
    )


def test_knowledge_ranks_titles_and_treats_operator_words_as_text(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "admin")
    base = f"/api/v1/campus/{NORTH.id}/knowledge"
    documents = (
        ("Radiator procedure", "Ask facilities to inspect the heating equipment."),
        ("Room checklist", "Check the radiator on the following scheduled visit."),
    )
    for title, body in documents:
        response = client.post(
            f"{base}/documents", json={"title": title, "body": body}, headers=csrf_headers(client)
        )
        assert response.status_code == 201
    for query in ("radiator", "radiator OR NOT", "How is the radiator inspected?"):
        response = client.get(base, params={"q": query})
        assert response.status_code == 200
        assert response.json()[0]["title"] == documents[0][0]
    assert client.get(base, params={"q": "the and not"}).json() == []


def test_repair_advice_abstains_when_photos_may_show_different_places():
    from app.modules.ai.schemas import ResolutionAssessment
    from app.modules.campus_operations.evidence import _reviewable_assessment

    result = ResolutionAssessment(
        assessment="NOT_RESOLVED",
        confidence="HIGH",
        same_location_likely="UNSURE",
        visible_changes=[],
        remaining_problems=["Unreliable claim"],
        uncertainties=[],
        summary="The photo may show a different place.",
    )
    advice = _reviewable_assessment(result)
    assert advice.assessment == "CANNOT_DETERMINE"
    assert advice.remaining_problems == []


def test_writing_queue_uses_saved_fields_and_deduplicates(client, db):
    from app.integrations.ai_providers.mock_provider import MockAIProvider
    from app.modules.campus_operations.drafts import run_next_analysis

    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    base = f"/api/v1/campus/{NORTH.id}"
    report = {
        "description": "Broken chair",
        "category": "furniture-damage",
        "location": HOSTEL_LOCATION.model_dump(mode="json"),
    }
    fields = {
        "description": report["description"],
        "category": report["category"],
        "location": str(HOSTEL_LOCATION.path[-1]),
    }
    saved = client.put(
        f"{base}/report-draft", data={"state": json.dumps(fields)}, headers=csrf_headers(client)
    ).json()
    url = f"{base}/report-draft/{saved['id']}/writing-jobs"

    def queue(payload):
        return client.post(
            url,
            json=payload,
            params={"updated_at": saved["updated_at"]},
            headers=csrf_headers(client),
        )

    assert queue({**report, "description": "Different report"}).status_code == 409
    first = queue(report)
    assert first.status_code == 202, first.text
    assert queue(report).json()["id"] == first.json()["id"]
    assert run_next_analysis(db, MockAIProvider(), slot="writing_job")
    draft = client.get(f"{base}/report-draft").json()
    assert draft["writing_job"]["status"] == "failed"
    _login(client, "admin")
    graph = next(
        run
        for run in client.get(f"{base}/agent-runs").json()
        if run["task"] == "campus-review-graph.v1"
    )
    assert graph["status"] == "failed"
    assert [
        (step["node"], step["status"]) for step in graph["steps"] if step["status"] != "running"
    ] == [
        ("routing", "completed"),
        ("investigation", "completed"),
        ("priority", "completed"),
        ("knowledge", "completed"),
        ("drafting", "failed"),
    ]
    _login(client, "student")
    assert draft["writing"] is None
    assert draft["updated_at"] == saved["updated_at"]


def test_incident_search_preserves_campus_and_department_scope(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    first = _submit(client, description="Damaged chair with a loose seat").json()
    endpoint = f"/api/v1/campus/{NORTH.id}/search"
    for user, expected in (
        ("student", [first["id"]]),
        ("facilities", [first["id"]]),
        ("network", []),
    ):
        _login(client, user)
        response = client.get(endpoint, params={"q": "loose seat"})
        assert response.status_code == 200
        assert [item["id"] for item in response.json()] == expected
    _login(client, "south-student")
    assert client.get(endpoint, params={"q": "loose seat"}).status_code == 404


def test_campus_clarification_and_cancellation_preserve_authorization(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    incident = _submit(client).json()
    path = f"/api/v1/campus/{NORTH.id}/incidents/{incident['id']}"
    _login(client, "network")
    assert (
        _transition(client, path, 1, "request_clarification", note="Which chair?").status_code
        == 404
    )
    _login(client, "facilities")
    assert (
        _transition(client, path, 1, "request_clarification", note="Which chair?").status_code
        == 200
    )
    assert _transition(client, path, 2, "acknowledge").status_code == 409
    _login(client, "student")
    assert (
        _transition(client, path, 2, "respond_clarification", note="Desk chair").status_code == 200
    )
    assert _transition(client, path, 2, "cancel").status_code == 409
    response = _transition(client, path, 3, "cancel")
    assert response.json()["status"] == "cancelled"
    assert response.json()["work_status"] == "cancelled"
    _login(client, "facilities")
    assert _transition(client, path, 4, "acknowledge").status_code == 409


def test_directory_search_and_asset_history_are_campus_scoped(client, db):
    seed_campus(db, DEMO_PASSWORD)
    _login(client, "student")
    base = f"/api/v1/campus/{NORTH.id}"
    response = client.get(f"{base}/directory-search", params={"q": "facilities"})
    assert response.status_code == 200, response.text
    assert "department" in {item["kind"] for item in response.json()}
    assets = [asset for asset in CATALOG.assets if asset.location.campus_id == NORTH.id]
    if assets:
        assert client.get(f"{base}/assets/{assets[0].id}/history").status_code == 200
    _login(client, "south-student")
    assert client.get(f"{base}/directory-search", params={"q": "facilities"}).status_code == 404
    if assets:
        assert client.get(f"{base}/assets/{assets[0].id}/history").status_code == 404


def test_admin_can_preview_and_publish_versioned_configuration(client, db):
    seed_campus(db, DEMO_PASSWORD)
    baseline = f"/api/v1/campus/{NORTH.id}"
    url = f"{baseline}/admin-configuration"
    _login(client, "student")
    assert client.get(url).status_code == 404
    _login(client, "admin")
    original = client.get(url).json()
    next_config = {**original, "version": "admin-review-v2"}
    change = {"expected_version": original["version"], "configuration": next_config}
    report = {
        "description": "Broken chair",
        "category": "furniture-damage",
        "location": HOSTEL_LOCATION.model_dump(mode="json"),
    }
    preview = client.post(
        f"{url}/preview", json={**change, "report": report}, headers=csrf_headers(client)
    )
    assert preview.json()["recommended_department"]["name"] == "Demo Facilities Management"
    _login(client, "student")
    assert client.put(url, json=change, headers=csrf_headers(client)).status_code == 404
    _login(client, "admin")
    result = client.put(url, json=change, headers=csrf_headers(client))
    assert result.status_code == 200, result.text
    assert client.get(url).json()["version"] == "admin-review-v2"
    assert client.put(url, json=change, headers=csrf_headers(client)).status_code == 409


def test_review_recovers_a_completed_draft_from_postgres(client, db):
    from app.integrations.ai_providers.base import AIResult
    from app.modules.campus_operations import knowledge, service, workflow
    from app.modules.incidents.contracts import IncidentReportInput
    from app.modules.users.service import get_user_by_email

    class WritingProvider:
        name = "ollama"
        model = "fixture"
        is_mock = False
        calls = 0

        def generate_structured(self, *, output_schema, **kwargs):
            payload = kwargs["content"][0].text
            assert payload.count("</report>") == 1
            assert r"\u003c/report>" in payload
            self.calls += 1
            return AIResult(
                output=output_schema(
                    subject="Repair the chair",
                    opening="Please review this damaged chair.",
                    requested_resolution="Please inspect and repair the chair.",
                    closing="Thank you.",
                ),
                provider=self.name,
                model=self.model,
                is_mock=False,
                latency_ms=1,
            )

    seed_campus(db, DEMO_PASSWORD)
    user = get_user_by_email(db, "student@campusos.example")
    assert user is not None
    report = IncidentReportInput(
        category="furniture-damage",
        description="Broken chair </report>",
        location=HOSTEL_LOCATION,
    )
    decision = service.preview_routing(db, NORTH.id, user.id, report)
    assert decision.recommended_department is not None
    basis = {
        "department_id": str(decision.recommended_department.id),
        "policy_version": decision.policy_version,
    }
    provider, job_id = WritingProvider(), uuid4()
    args = (db, provider, NORTH.id, user.id, report, basis)
    first = workflow.run_review(*args, 1, job_id, False)
    db.expire_all()
    assert workflow.run_review(*args, 2, job_id, False) == first
    assert provider.calls == 1
    admin = get_user_by_email(db, "admin@campusos.example")
    assert admin is not None
    guidance = knowledge.publish(
        db,
        NORTH.id,
        admin.id,
        knowledge.DocumentInput(
            title="Broken chair furniture damage repair",
            body="Report broken chair furniture damage for inspection by campus facilities.",
        ),
    )
    refreshed = workflow.run_review(*args, 3, job_id, False)
    assert guidance.id in {source.id for source in refreshed.sources}
    assert provider.calls == 2
    assert workflow.run_review(*args, 4, job_id, False) == refreshed
    assert provider.calls == 2
