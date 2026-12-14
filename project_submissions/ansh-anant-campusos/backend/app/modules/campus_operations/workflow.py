# Copyright (c) 2026 Ansh Upadhyay for original CampusOS AI contributions.
"""Execute scoped review steps and persist their redacted journal."""

from collections.abc import Callable
from time import monotonic
from typing import TypedDict
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.common.time import utc_now
from app.core.errors import BusinessRuleError
from app.integrations.ai_providers.base import AIProvider
from app.modules.campus_operations import knowledge, perception, service
from app.modules.campus_operations.models import CampusAgentRun
from app.modules.campus_operations.schemas import ReviewInsights, Role
from app.modules.incidents.contracts import IncidentReportInput


class ReviewState(TypedDict, total=False):
    related_building_reports: int | None
    priority: str
    sources: list[knowledge.Citation]
    draft: perception.DraftLanguageRead


def run_review(
    db: Session,
    provider: AIProvider,
    campus_id: UUID,
    student_id: UUID,
    report: IncidentReportInput,
    approval_basis: dict[str, str],
    attempt: int,
    job_id: UUID,
    used_image: bool,
) -> perception.DraftLanguageRead:
    service.require_membership(db, campus_id, student_id, Role.STUDENT)
    key = job_id.hex
    previous = list(
        db.scalars(
            select(CampusAgentRun)
            .where(
                CampusAgentRun.campus_id == campus_id,
                CampusAgentRun.actor_id == student_id,
                CampusAgentRun.task == "campus-review-graph.v1",
                CampusAgentRun.input_hash == key,
            )
            .order_by(CampusAgentRun.created_at.desc(), CampusAgentRun.id)
        )
    )
    for prior in previous:
        if prior.status == "running":
            prior.status = "failed"
            prior.error_code = "INTERRUPTED"
    recovered = next(
        (
            item.result["draft"]
            for item in previous
            if item.status == "succeeded" and item.result and "draft" in item.result
        ),
        None,
    )
    # Each lease attempt gets its own run ID. A late worker cannot overwrite another trace.
    run = CampusAgentRun(
        input_hash=key,
        campus_id=campus_id,
        actor_id=student_id,
        task="campus-review-graph.v1",
        provider=provider.name,
        model=provider.model,
        status="running",
        used_image=used_image,
    )
    db.add(run)
    db.commit()
    steps: list[dict] = []
    insights: ReviewInsights | None = None

    def journal(node: str, status: str, duration_ms: int | None = None) -> None:
        dependency = next((step["node"] for step in reversed(steps) if step["node"] != node), None)
        steps.append(
            {
                "node": node,
                "status": status,
                "attempt": attempt,
                "at": utc_now().isoformat(),
                "duration_ms": duration_ms,
                "depends_on": dependency,
            }
        )
        run.result = {"steps": list(steps)}
        db.commit()

    def node(name: str, execute: Callable[[ReviewState], ReviewState]):
        def execute_logged(state: ReviewState) -> ReviewState:
            journal(name, "running")
            started = monotonic()
            try:
                result = execute(state)
            except Exception:
                journal(name, "failed", int((monotonic() - started) * 1000))
                raise
            journal(name, "completed", int((monotonic() - started) * 1000))
            return result

        return execute_logged

    def routing(_: ReviewState) -> ReviewState:
        decision = service.preview_routing(db, campus_id, student_id, report)
        if not decision.recommended_department or (
            str(decision.recommended_department.id) != approval_basis["department_id"]
            or decision.policy_version != approval_basis["policy_version"]
        ):
            raise BusinessRuleError("Campus routing has changed.")
        return {}

    def investigation(_: ReviewState) -> ReviewState:
        nonlocal insights
        insights = service.review_insights(db, campus_id, student_id, report)
        return {"related_building_reports": insights.related_building_reports}

    def priority(_: ReviewState) -> ReviewState:
        assert insights is not None
        return {"priority": insights.priority}

    def guidance(_: ReviewState) -> ReviewState:
        return {
            "sources": knowledge.retrieve(
                db, campus_id, student_id, f"{report.category} {report.description}"[:220]
            )
        }

    def write(state: ReviewState) -> ReviewState:
        return {
            "draft": perception.draft_language(
                db,
                provider,
                campus_id,
                student_id,
                report.description,
                report.category,
                sources=state["sources"],
            )
        }

    agents = (
        ("routing", routing),
        ("investigation", investigation),
        ("priority", priority),
        ("knowledge", guidance),
    )
    output: ReviewState = {}
    try:
        for name, execute in agents:
            output.update(node(name, execute)(output))
        checkpoint = (
            perception.DraftLanguageRead.model_validate(recovered)
            if recovered is not None
            else None
        )
        if checkpoint is not None and checkpoint.sources == output["sources"]:
            output.update(node("recover_draft", lambda _: {"draft": checkpoint})(output))
        else:
            output.update(node("drafting", write)(output))
    except Exception as exc:
        run.status = "failed"
        run.error_code = getattr(exc, "code", "WORKFLOW_ERROR")
        db.commit()
        raise
    run.status = "succeeded"
    run.result = {"steps": steps, "draft": output["draft"].model_dump(mode="json")}
    db.commit()
    return output["draft"]
