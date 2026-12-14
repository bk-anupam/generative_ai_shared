from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from pydantic import ValidationError

from app.core.config import get_settings
from app.core.database import DbSession
from app.core.errors import BusinessRuleError
from app.core.rate_limit import RateLimit
from app.integrations.ai_providers.base import AIProvider
from app.integrations.ai_providers.factory import get_ai_provider
from app.integrations.ai_providers.ollama_provider import OllamaProvider
from app.integrations.storage.base import StorageService
from app.integrations.storage.factory import get_storage
from app.modules.ai.schemas import ResolutionAssessment
from app.modules.auth.dependencies import CurrentUser
from app.modules.campus_operations import (
    admin_configuration,
    drafts,
    evidence,
    knowledge,
    perception,
    service,
)
from app.modules.campus_operations.configuration import read_catalog
from app.modules.campus_operations.schemas import (
    AssetHistory,
    CampusAccess,
    CatalogRead,
    DirectoryHit,
    EventRead,
    EvidenceRead,
    ExplorerRead,
    IncidentRead,
    IncidentSearchHit,
    NoticeRead,
    ReviewInsights,
    Role,
    SubmitIncident,
    TransitionCommand,
)
from app.modules.incidents.contracts import IncidentReportInput
from app.modules.routing.contracts import RoutingConfiguration, RoutingDecision

router = APIRouter(prefix="/campus", tags=["campus operations"])
Storage = Annotated[StorageService, Depends(get_storage)]
Provider = Annotated[AIProvider, Depends(get_ai_provider)]


@router.get("", response_model=list[CampusAccess])
def workspaces(user: CurrentUser, db: DbSession):
    return service.memberships(db, user.id)


@router.post("/enroll-student", response_model=list[CampusAccess])
def enroll_student(user: CurrentUser, db: DbSession):
    return service.enroll_demo_student(db, user.id)


@router.get("/{campus_id}/report-draft", response_model=drafts.DraftRead | None)
def get_draft(campus_id: UUID, user: CurrentUser, db: DbSession, response: Response):
    response.headers["Cache-Control"] = "private, no-store"
    return drafts.get(db, campus_id, user.id)


@router.put(
    "/{campus_id}/report-draft",
    response_model=drafts.DraftRead,
    dependencies=[Depends(RateLimit("campus-draft-save", times=20, seconds=60))],
)
def save_draft(
    campus_id: UUID,
    user: CurrentUser,
    db: DbSession,
    state: Annotated[str, Form(max_length=22000)],
    files: Annotated[list[UploadFile] | None, File()] = None,
):
    try:
        data = drafts.DraftInput.model_validate_json(state)
    except ValidationError as exc:
        raise BusinessRuleError("Check the report draft details.") from exc
    if files and len(files) > 5:
        raise BusinessRuleError("A report draft can contain up to five photos.")
    images = tuple(file.file.read(get_settings().max_upload_bytes + 1) for file in files or ())
    return drafts.save(db, campus_id, user.id, data, images)


@router.get("/{campus_id}/report-draft/{draft_id}/evidence/{index}")
def read_draft_photo(campus_id: UUID, draft_id: UUID, index: int, user: CurrentUser, db: DbSession):
    data, mime_type = drafts.photo(db, campus_id, user.id, draft_id, index)
    return Response(data, media_type=mime_type, headers={"Cache-Control": "private, no-store"})


@router.delete("/{campus_id}/report-draft/{draft_id}", status_code=204)
def remove_draft(
    campus_id: UUID, draft_id: UUID, updated_at: datetime, user: CurrentUser, db: DbSession
):
    drafts.remove(db, campus_id, user.id, draft_id, updated_at)


@router.post(
    "/{campus_id}/report-draft/{draft_id}/analysis-jobs",
    response_model=drafts.AnalysisJob,
    status_code=202,
    dependencies=[Depends(RateLimit("campus-analysis", times=6, seconds=60))],
)
def queue_draft_analysis(
    campus_id: UUID, draft_id: UUID, updated_at: datetime, user: CurrentUser, db: DbSession
):
    return drafts.queue_analysis(db, campus_id, user.id, draft_id, updated_at)


@router.delete("/{campus_id}/report-draft/{draft_id}/analysis-jobs", status_code=204)
def cancel_draft_analysis(campus_id: UUID, draft_id: UUID, user: CurrentUser, db: DbSession):
    drafts.cancel_analysis(db, campus_id, user.id, draft_id)


@router.post(
    "/{campus_id}/report-draft/{draft_id}/analysis",
    response_model=perception.PerceptionRead,
    dependencies=[Depends(RateLimit("campus-analysis", times=6, seconds=60))],
)
def analyze_draft(
    campus_id: UUID,
    draft_id: UUID,
    updated_at: datetime,
    user: CurrentUser,
    db: DbSession,
    provider: Provider,
):
    return drafts.analyze(db, provider, campus_id, user.id, draft_id, updated_at)


@router.post(
    "/{campus_id}/analysis",
    response_model=perception.PerceptionRead,
    dependencies=[Depends(RateLimit("campus-analysis", times=6, seconds=60))],
)
def analyze_report(
    campus_id: UUID,
    user: CurrentUser,
    db: DbSession,
    provider: Provider,
    description: Annotated[str, Form(max_length=5000)] = "",
    file: UploadFile | None = None,
):
    data = file.file.read(get_settings().max_upload_bytes + 1) if file is not None else None
    return perception.analyze(db, provider, campus_id, user.id, description, data)


@router.get("/{campus_id}/analysis-health", response_model=dict[str, str])
def analysis_health(campus_id: UUID, user: CurrentUser, db: DbSession, provider: Provider):
    service.require_membership(db, campus_id, user.id, Role.STUDENT)
    status = (
        provider.health()
        if isinstance(provider, OllamaProvider)
        else "mock"
        if provider.is_mock
        else "unavailable"
    )
    return {"status": status, "provider": provider.name, "model": provider.model}


@router.post(
    "/{campus_id}/report-draft/{draft_id}/writing-jobs",
    response_model=drafts.AnalysisJob,
    status_code=202,
    dependencies=[Depends(RateLimit("campus-draft", times=6, seconds=60))],
)
def queue_writing(
    campus_id: UUID,
    draft_id: UUID,
    updated_at: datetime,
    user: CurrentUser,
    db: DbSession,
    report: IncidentReportInput,
):
    return drafts.queue_writing(db, campus_id, user.id, draft_id, updated_at, report)


@router.post(
    "/{campus_id}/draft-language",
    response_model=perception.DraftLanguageRead,
    dependencies=[Depends(RateLimit("campus-draft", times=6, seconds=60))],
)
def draft_language(
    campus_id: UUID,
    user: CurrentUser,
    db: DbSession,
    provider: Provider,
    report: IncidentReportInput,
):
    decision = service.preview_routing(db, campus_id, user.id, report)
    if decision.requires_manual_triage or decision.recommended_department is None:
        raise BusinessRuleError("Use the standard draft for campus triage.")
    return perception.draft_language(
        db, provider, campus_id, user.id, report.description, report.category
    )


@router.get("/{campus_id}/agent-runs", response_model=list[perception.AgentRunRead])
def agent_runs(campus_id: UUID, user: CurrentUser, db: DbSession):
    return perception.list_runs(db, campus_id, user.id)


@router.get("/{campus_id}/search", response_model=list[IncidentSearchHit])
def search_incidents(
    campus_id: UUID, user: CurrentUser, db: DbSession, q: str = Query(min_length=3, max_length=100)
):
    member = service.require_membership(db, campus_id, user.id)
    return service.search_incidents(db, member, q)


@router.get("/{campus_id}/admin-configuration", response_model=RoutingConfiguration)
def read_configuration(campus_id: UUID, user: CurrentUser, db: DbSession):
    return admin_configuration.read(db, campus_id, user.id)


@router.put("/{campus_id}/admin-configuration", response_model=RoutingConfiguration)
def publish_configuration(
    campus_id: UUID, user: CurrentUser, db: DbSession, data: admin_configuration.ConfigurationChange
):
    return admin_configuration.replace(db, campus_id, user.id, data)


@router.post("/{campus_id}/admin-configuration/preview", response_model=RoutingDecision)
def preview_configuration(
    campus_id: UUID,
    user: CurrentUser,
    db: DbSession,
    data: admin_configuration.ConfigurationPreview,
):
    return admin_configuration.preview(db, campus_id, user.id, data)


@router.get("/{campus_id}/directory-search", response_model=list[DirectoryHit])
def search_directory(
    campus_id: UUID, user: CurrentUser, db: DbSession, q: str = Query(min_length=3, max_length=100)
):
    member = service.require_membership(db, campus_id, user.id)
    return service.search_directory(db, member, q.strip()) if len(q.strip()) >= 3 else []


@router.get("/{campus_id}/assets/{asset_id}/history", response_model=AssetHistory)
def asset_history(campus_id: UUID, asset_id: UUID, user: CurrentUser, db: DbSession):
    member = service.require_membership(db, campus_id, user.id)
    return service.asset_history(db, member, asset_id)


@router.post("/{campus_id}/review-insights", response_model=ReviewInsights)
def review_insights(campus_id: UUID, user: CurrentUser, db: DbSession, report: IncidentReportInput):
    return service.review_insights(db, campus_id, user.id, report)


@router.get("/{campus_id}/summary", response_model=dict[str, int])
def summary(campus_id: UUID, user: CurrentUser, db: DbSession):
    return service.status_totals(db, service.require_membership(db, campus_id, user.id))


@router.post(
    "/{campus_id}/routing-preview",
    response_model=RoutingDecision,
    dependencies=[Depends(RateLimit("campus-preview", times=25, seconds=60))],
)
def preview(campus_id: UUID, data: IncidentReportInput, user: CurrentUser, db: DbSession):
    return service.preview_routing(db, campus_id, user.id, data)


@router.get("/{campus_id}/notifications", response_model=list[NoticeRead])
def notices(campus_id: UUID, user: CurrentUser, db: DbSession):
    member = service.require_membership(db, campus_id, user.id)
    if (user.notification_preferences or {}).get("status_changes", True) is False:
        return []
    return service.list_notices(db, member)


@router.post("/{campus_id}/notifications/mark-read", status_code=204)
def mark_notices_read(
    campus_id: UUID, user: CurrentUser, db: DbSession, event_id: UUID | None = None
):
    member = service.require_membership(db, campus_id, user.id)
    service.mark_notices_read(db, member, event_id)


@router.get("/{campus_id}/knowledge", response_model=list[knowledge.Citation])
def search_knowledge(
    campus_id: UUID, user: CurrentUser, db: DbSession, q: str = Query(min_length=3, max_length=180)
):
    return knowledge.retrieve(db, campus_id, user.id, q)


@router.get("/{campus_id}/knowledge/documents", response_model=list[knowledge.Citation])
def knowledge_history(campus_id: UUID, user: CurrentUser, db: DbSession):
    return knowledge.history(db, campus_id, user.id)


@router.post("/{campus_id}/knowledge/documents", response_model=knowledge.Citation, status_code=201)
def publish_knowledge(
    campus_id: UUID, user: CurrentUser, db: DbSession, data: knowledge.DocumentInput
):
    return knowledge.publish(db, campus_id, user.id, data)


@router.delete("/{campus_id}/knowledge/documents/{document_id}", status_code=204)
def retire_knowledge(campus_id: UUID, document_id: UUID, user: CurrentUser, db: DbSession):
    knowledge.retire(db, campus_id, user.id, document_id)


@router.get("/{campus_id}/explorer", response_model=ExplorerRead)
def explorer(campus_id: UUID, user: CurrentUser, db: DbSession, location_id: UUID | None = None):
    return service.explore(db, campus_id, user.id, location_id)


@router.get("/{campus_id}/catalog", response_model=CatalogRead)
def catalog(campus_id: UUID, user: CurrentUser, db: DbSession):
    member = service.require_membership(db, campus_id, user.id)
    return read_catalog(db, campus_id, include_departments=member.role == Role.ADMIN)


@router.get("/{campus_id}/incidents", response_model=list[IncidentRead])
def incidents(campus_id: UUID, user: CurrentUser, db: DbSession, offset: int = Query(0, ge=0)):
    member = service.require_membership(db, campus_id, user.id)
    return service.list_incidents(db, member, offset)


@router.post(
    "/{campus_id}/incidents",
    response_model=IncidentRead,
    status_code=201,
    dependencies=[Depends(RateLimit("campus-submission", times=20, seconds=60))],
)
def submit(campus_id: UUID, data: SubmitIncident, user: CurrentUser, db: DbSession):
    return service.submit(db, campus_id, user.id, data)


@router.post("/{campus_id}/confirmed-incidents", response_model=IncidentRead, status_code=201)
def submit_confirmed(
    campus_id: UUID,
    user: CurrentUser,
    db: DbSession,
    storage: Storage,
    report: Annotated[str, Form(max_length=22000)],
    files: Annotated[list[UploadFile] | None, File()] = None,
):
    try:
        data = SubmitIncident.model_validate_json(report)
    except ValidationError as exc:
        raise BusinessRuleError("Review the complaint fields and try again.") from exc
    if data.approved_complaint is None or (files and len(files) > 5):
        raise BusinessRuleError("Approve the complaint and attach no more than five photos.")
    images = tuple(file.file.read(get_settings().max_upload_bytes + 1) for file in files or ())
    return service.submit(db, campus_id, user.id, data, storage=storage, photos=images)


@router.get("/{campus_id}/incidents/{incident_id}", response_model=IncidentRead)
def incident(campus_id: UUID, incident_id: UUID, user: CurrentUser, db: DbSession):
    member = service.require_membership(db, campus_id, user.id)
    return service.get_incident(db, member, incident_id)


@router.get("/{campus_id}/incidents/{incident_id}/events", response_model=list[EventRead])
def events(campus_id: UUID, incident_id: UUID, user: CurrentUser, db: DbSession):
    member = service.require_membership(db, campus_id, user.id)
    return service.list_events(db, member, incident_id)


@router.post(
    "/{campus_id}/incidents/{incident_id}/repair-advice",
    response_model=ResolutionAssessment,
    dependencies=[Depends(RateLimit("campus-repair-advice", times=4, seconds=60))],
)
def repair_advice(
    campus_id: UUID,
    incident_id: UUID,
    user: CurrentUser,
    db: DbSession,
    provider: Provider,
    storage: Storage,
):
    member = service.require_membership(db, campus_id, user.id, Role.STUDENT)
    return evidence.compare_repair(db, storage, provider, member, incident_id)


@router.get("/{campus_id}/incidents/{incident_id}/evidence", response_model=list[EvidenceRead])
def list_evidence(campus_id: UUID, incident_id: UUID, user: CurrentUser, db: DbSession):
    member = service.require_membership(db, campus_id, user.id)
    return evidence.list_files(db, member, incident_id)


@router.post(
    "/{campus_id}/incidents/{incident_id}/evidence",
    response_model=EvidenceRead,
    status_code=201,
    dependencies=[Depends(RateLimit("campus-evidence", times=20, seconds=60))],
)
def upload_evidence(
    campus_id: UUID,
    incident_id: UUID,
    file: UploadFile,
    user: CurrentUser,
    db: DbSession,
    storage: Storage,
):
    member = service.require_membership(db, campus_id, user.id, lock=True)
    return evidence.upload(
        db, storage, member, incident_id, file.file.read(get_settings().max_upload_bytes + 1)
    )


@router.get("/{campus_id}/incidents/{incident_id}/evidence/{evidence_id}")
def download_evidence(
    campus_id: UUID,
    incident_id: UUID,
    evidence_id: UUID,
    user: CurrentUser,
    db: DbSession,
    storage: Storage,
):
    member = service.require_membership(db, campus_id, user.id)
    content, mime = evidence.get_file(db, storage, member, incident_id, evidence_id)
    return Response(content, media_type=mime, headers={"Cache-Control": "no-store"})


@router.post(
    "/{campus_id}/incidents/{incident_id}/transitions",
    response_model=IncidentRead,
    dependencies=[Depends(RateLimit("campus-transition", times=60, seconds=60))],
)
def transition(
    campus_id: UUID,
    incident_id: UUID,
    command: TransitionCommand,
    user: CurrentUser,
    db: DbSession,
):
    return service.transition(db, campus_id, user.id, incident_id, command)
