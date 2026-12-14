"""Versioned campus knowledge and lexical retrieval from active documents."""

import re
from typing import Annotated
from uuid import UUID

from pydantic import AnyHttpUrl, StringConstraints
from sqlalchemy import func, literal_column, select, update
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.modules.campus.contracts import DomainContract
from app.modules.campus_operations.models import CampusKnowledgeDocument as Document
from app.modules.campus_operations.models import CampusSite
from app.modules.campus_operations.schemas import Role
from app.modules.campus_operations.service import require_membership


class DocumentInput(DomainContract):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=160)]
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=20000)]
    source_url: AnyHttpUrl | None = None


class Citation(DomainContract):
    id: UUID
    title: str
    version: int
    source_url: str | None
    excerpt: str
    active: bool


def _citation(document: Document, excerpt: str | None = None) -> Citation:
    return Citation(
        id=document.id,
        title=document.title,
        version=document.version,
        source_url=document.source_url,
        excerpt=excerpt or document.body[:500],
        active=document.active,
    )


def publish(db: Session, campus_id: UUID, actor_id: UUID, data: DocumentInput) -> Citation:
    require_membership(db, campus_id, actor_id, Role.ADMIN)
    db.execute(select(CampusSite.id).where(CampusSite.id == campus_id).with_for_update())
    same_title = (Document.campus_id == campus_id, Document.title == data.title)
    version = db.scalar(select(func.max(Document.version)).where(*same_title)) or 0
    db.execute(update(Document).where(*same_title, Document.active.is_(True)).values(active=False))
    document = Document(
        campus_id=campus_id,
        publisher_id=actor_id,
        title=data.title,
        version=version + 1,
        body=data.body,
        source_url=str(data.source_url) if data.source_url else None,
        active=True,
    )
    db.add(document)
    db.commit()
    return _citation(document)


def retire(db: Session, campus_id: UUID, actor_id: UUID, document_id: UUID) -> None:
    require_membership(db, campus_id, actor_id, Role.ADMIN)
    document = db.scalar(
        select(Document)
        .where(Document.campus_id == campus_id, Document.id == document_id)
        .with_for_update()
    )
    if document is None:
        raise NotFoundError("Campus document not found.")
    document.active = False
    db.commit()


def history(db: Session, campus_id: UUID, actor_id: UUID) -> list[Citation]:
    require_membership(db, campus_id, actor_id, Role.ADMIN)
    return [
        _citation(row)
        for row in db.scalars(
            select(Document)
            .where(
                Document.campus_id == campus_id,
            )
            .order_by(Document.created_at.desc(), Document.id)
            .limit(50)
        )
    ]


def retrieve(db: Session, campus_id: UUID, actor_id: UUID, query: str) -> list[Citation]:
    require_membership(db, campus_id, actor_id)
    terms = list(dict.fromkeys(re.findall(r"[^\W_]{3,}", query.casefold())))[:12]
    if not terms:
        return []
    title = func.setweight(func.to_tsvector("english", Document.title), literal_column("'A'"))
    body = func.setweight(func.to_tsvector("english", Document.body), literal_column("'D'"))
    vector = title.op("||")(body).self_group()
    # Parse each token as plain text, so words such as OR never become query operators.
    match = func.plainto_tsquery("english", terms[0])
    for term in terms[1:]:
        match = match.op("||")(func.plainto_tsquery("english", term))
    match = match.self_group()
    rows = db.execute(
        select(
            Document,
            func.ts_headline(
                "english",
                Document.body,
                match,
                "StartSel=__match_start__, StopSel=__match_end__, "
                "MaxWords=45, MinWords=12, MaxFragments=1",
            ),
        )
        .where(Document.campus_id == campus_id, Document.active.is_(True), vector.op("@@")(match))
        .order_by(func.ts_rank_cd(vector, match).desc(), Document.id)
        .limit(5)
    )
    return [
        _citation(
            document, excerpt.replace("__match_start__", "").replace("__match_end__", "")[:500]
        )
        for document, excerpt in rows
    ]
