"""
Cluster-walk helper — reused by the provenance endpoint (7B) and the
summary service (7C). Factored here so neither needs an HTTP round-trip.
"""

from sqlalchemy.orm import Session as DBSession

from models import Event, RawSource
from schemas import ProvenanceMemberOut


def walk_cluster(event: Event, db: DBSession) -> list[ProvenanceMemberOut]:
    """Return every cluster member for *event*, canonical first.

    Handles null cluster_id (singleton) as a single-member list — that
    branch is load-bearing for events that were never merged by fusion.
    """
    if event.cluster_id is not None:
        members = (
            db.query(Event)
            .filter(
                Event.session_id == event.session_id,
                Event.cluster_id == event.cluster_id,
            )
            .all()
        )
    else:
        members = [event]

    # Canonical first; within non-canonical sort by source_id (None → "" < UUID)
    members.sort(key=lambda e: (not e.is_canonical, e.source_id or ""))

    result: list[ProvenanceMemberOut] = []
    for m in members:
        src_kind = src_label = None
        if m.source_id:
            src = db.get(RawSource, m.source_id)
            if src:
                src_kind = src.kind
                src_label = src.filename
        result.append(
            ProvenanceMemberOut(
                event_id=m.id,
                is_canonical=m.is_canonical,
                source_id=m.source_id,
                source_kind=src_kind,
                source_label=src_label,
                source_snippet=m.source_snippet,
                is_negation=bool((m.structured or {}).get("is_negation", False)),
                confidence=m.confidence,
                description=m.description,
            )
        )
    return result
