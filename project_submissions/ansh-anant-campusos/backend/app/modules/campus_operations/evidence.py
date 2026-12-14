from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import AIUnavailableError, InvalidTransitionError, NotFoundError
from app.integrations.ai_providers.base import AIProvider, AIProviderError
from app.integrations.storage.base import StorageService
from app.modules.ai.agents.resolution_agent import compare_photos
from app.modules.ai.image_prep import prepare_for_model
from app.modules.ai.schemas import ResolutionAssessment
from app.modules.campus_operations.models import (
    CampusAgentRun,
    CampusIncidentEvidence,
    CampusMembership,
)
from app.modules.campus_operations.schemas import EvidenceRead, Role
from app.modules.campus_operations.service import scoped_incident
from app.modules.evidence.image_validation import validate_and_clean_image


def _scoped_files(member: CampusMembership, incident_id: UUID):
    return select(CampusIncidentEvidence).where(
        CampusIncidentEvidence.campus_id == member.campus_id,
        CampusIncidentEvidence.incident_id == incident_id,
    )


def list_files(db: Session, member: CampusMembership, incident_id: UUID) -> list[EvidenceRead]:
    scoped_incident(db, member, incident_id)
    return [
        EvidenceRead.model_validate(item, from_attributes=True)
        for item in db.scalars(
            _scoped_files(member, incident_id)
            .order_by(CampusIncidentEvidence.created_at, CampusIncidentEvidence.id)
            .limit(30)
        )
    ]


def upload(
    db: Session, storage: StorageService, member: CampusMembership, incident_id: UUID, data: bytes
) -> EvidenceRead:
    incident = scoped_incident(db, member, incident_id, lock=True)
    if member.role == Role.STUDENT and incident.status in {"triage", "assigned", "in_progress"}:
        kind = "report"
    elif member.role == Role.STAFF and incident.status in {"in_progress", "awaiting_verification"}:
        kind = "completion"
    else:
        raise InvalidTransitionError("Evidence cannot be added to this incident at this stage.")
    image = validate_and_clean_image(data, max_bytes=get_settings().max_upload_bytes)
    query = _scoped_files(member, incident_id)
    existing = db.scalar(
        query.where(
            CampusIncidentEvidence.kind == kind, CampusIncidentEvidence.checksum == image.checksum
        )
    )
    if existing is not None:
        return EvidenceRead.model_validate(existing, from_attributes=True)
    if len(db.scalars(query.limit(30)).all()) >= 30:
        raise InvalidTransitionError("This incident already has the maximum number of photos.")
    evidence_id = uuid4()
    key = f"campus/{member.campus_id}/{incident_id}/{evidence_id}.{image.extension}"
    storage.save(key, image.data)
    evidence = CampusIncidentEvidence(
        id=evidence_id,
        campus_id=member.campus_id,
        incident_id=incident_id,
        uploader_id=member.user_id,
        kind=kind,
        storage_key=key,
        mime_type=image.mime_type,
        checksum=image.checksum,
    )
    db.add(evidence)
    try:
        db.commit()
    except Exception:
        db.rollback()
        storage.delete(key)
        raise
    return EvidenceRead.model_validate(evidence, from_attributes=True)


def get_file(
    db: Session,
    storage: StorageService,
    member: CampusMembership,
    incident_id: UUID,
    evidence_id: UUID,
) -> tuple[bytes, str]:
    scoped_incident(db, member, incident_id)
    item = db.scalar(
        _scoped_files(member, incident_id).where(CampusIncidentEvidence.id == evidence_id)
    )
    if item is None:
        raise NotFoundError("Photo not found.")
    try:
        return storage.read(item.storage_key), item.mime_type
    except FileNotFoundError as exc:
        raise NotFoundError("Photo not found.") from exc


def _reviewable_assessment(result: ResolutionAssessment) -> ResolutionAssessment:
    if result.same_location_likely == "YES" and result.confidence != "LOW":
        return result
    return result.model_copy(
        update={
            "assessment": "CANNOT_DETERMINE",
            "confidence": "LOW",
            "summary": "Comparison inconclusive. Review the photos before deciding.",
            "visible_changes": [],
            "remaining_problems": [],
            "uncertainties": [],
        }
    )


def compare_repair(
    db: Session,
    storage: StorageService,
    provider: AIProvider,
    member: CampusMembership,
    incident_id: UUID,
) -> ResolutionAssessment:
    incident = scoped_incident(db, member, incident_id)
    if incident.status != "awaiting_verification":
        raise InvalidTransitionError("Compare evidence after the department requests verification.")
    photos = list_files(db, member, incident_id)
    before = next((photo for photo in photos if photo.kind == "report"), None)
    after = next((photo for photo in reversed(photos) if photo.kind == "completion"), None)
    if before is None or after is None:
        raise InvalidTransitionError("An original and a completion photo are required.")
    if provider.is_mock or provider.name != "ollama":
        raise AIUnavailableError("Photo comparison is unavailable. Review the evidence yourself.")
    original, _ = get_file(db, storage, member, incident_id, before.id)
    completion, _ = get_file(db, storage, member, incident_id, after.id)
    run = CampusAgentRun(
        campus_id=member.campus_id,
        actor_id=member.user_id,
        task="campus-verification.v1",
        provider=provider.name,
        model=provider.model,
        status="running",
        used_image=True,
    )
    db.add(run)
    db.commit()
    try:
        result = compare_photos(
            provider, prepare_for_model(original), prepare_for_model(completion)
        ).output
    except AIProviderError as exc:
        run.status = "failed"
        run.error_code = exc.code
        db.commit()
        raise AIUnavailableError("Photo comparison failed. Review the evidence yourself.") from exc
    result = _reviewable_assessment(result)
    run.status = "succeeded"
    run.result = result.model_dump(mode="json")
    db.commit()
    return result
