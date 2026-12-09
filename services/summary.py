"""
Generate a doctor-facing clinical summary for a session's verified timeline.
Assembles provenance via walk_cluster (7B), calls Gemini once, validates output.
No DB mutations.
"""

from __future__ import annotations

import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from google.genai.errors import ClientError, ServerError
from sqlalchemy.orm import Session as DBSession

from models import Conflict, Event
from schemas import (
    ProvenanceMemberOut,
    SummaryOut,
    SummarySectionEntryOut,
    SummarySectionOut,
)
from services.gemini_client import GeminiParseError, gemini_client
from services.provenance import walk_cluster

logger = logging.getLogger(__name__)

_summary_prompt = (
    Path(__file__).parent.parent / "prompts" / "clinical_summary.txt"
).read_text()

# ── Retry configuration ────────────────────────────────────────────────────────
_MAX_RETRIES = 3        # attempts after the first try
_BASE_DELAY  = 1.0      # seconds; doubles each attempt
_JITTER      = 0.5      # max random seconds added to each delay


class SummaryServiceBusyError(Exception):
    """Raised after all retries are exhausted on transient provider errors."""


def _retry_after_seconds(exc: Exception) -> float | None:
    """Extract Retry-After header value from an API error response."""
    try:
        response = getattr(exc, "response", None)
        if response is not None:
            # httpx.Response / requests.Response — both expose .headers
            raw = (response.headers.get("retry-after")
                   or response.headers.get("Retry-After"))
            if raw:
                return float(raw)
    except Exception:
        pass
    return None


def _is_transient(exc: Exception) -> bool:
    """True for 503, 500 (ServerError) and 429 (rate-limit, a ClientError)."""
    if isinstance(exc, ServerError) and exc.code in (500, 503):
        return True
    if isinstance(exc, ClientError) and exc.code == 429:
        return True
    return False


def _call_with_retry(prompt: str, payload: dict) -> dict:
    """
    Call gemini_client.json_completion with exponential-backoff retry on
    transient provider errors (503 / 500 / 429).

    - GeminiParseError is never retried (the model returned bad JSON; retrying
      won't help and may waste quota).
    - ClientError with any other 4xx code is never retried (real client-side
      error; retrying would be wrong).
    - After _MAX_RETRIES exhausted, raises SummaryServiceBusyError.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return gemini_client.json_completion(prompt, payload)
        except GeminiParseError:
            raise  # not transient
        except Exception as exc:
            if not _is_transient(exc) or attempt == _MAX_RETRIES:
                last_exc = exc
                break
            # Honour Retry-After if present; otherwise exponential backoff + jitter
            delay = _retry_after_seconds(exc) or (
                _BASE_DELAY * (2 ** attempt) + random.uniform(0, _JITTER)
            )
            logger.warning(
                "Summary call hit transient error (attempt %d/%d, code=%s) — "
                "retrying in %.1fs",
                attempt + 1,
                _MAX_RETRIES,
                getattr(exc, "code", "?"),
                delay,
            )
            time.sleep(delay)
            last_exc = exc

    if _is_transient(last_exc):
        raise SummaryServiceBusyError(
            "The summary service is busy right now. Please try again in a moment."
        ) from last_exc
    raise last_exc  # type: ignore[misc]


def generate_summary(session_id: str, db: DBSession) -> SummaryOut:
    """Build event+provenance payload, call Gemini, validate, return SummaryOut."""

    # ── 1. Canonical events — same query + sort as get_timeline ──────────────
    canonical = (
        db.query(Event)
        .filter(Event.session_id == session_id, Event.is_canonical == True)  # noqa: E712
        .all()
    )
    canonical.sort(key=lambda e: (e.date_start is None, e.date_start, -e.date_confidence))

    if not canonical:
        raise ValueError("No canonical events found — run Extract then Generate Timeline first")

    # ── 2. Walk clusters for provenance; build LLM input ─────────────────────
    citations: dict[str, list[ProvenanceMemberOut]] = {}
    events_payload: list[dict] = []

    for ev in canonical:
        members = walk_cluster(ev, db)
        citations[ev.id] = members
        sources = [
            {
                "kind": m.source_kind or "interview",
                "label": m.source_label,
                "snippet": m.source_snippet,
            }
            for m in members
        ]
        events_payload.append(
            {
                "event_id": ev.id,
                "event_type": ev.event_type,
                "description": ev.description,
                "date_raw": ev.date_raw or "",
                "date_precision": ev.date_precision or "unknown",
                "date_confidence": round(ev.date_confidence, 2),
                "confidence": round(ev.confidence, 2),
                "is_negation": bool((ev.structured or {}).get("is_negation", False)),
                "sources": sources,
            }
        )

    # ── 3. Conflicts — read what fusion already produced ─────────────────────
    conflicts = db.query(Conflict).filter(Conflict.session_id == session_id).all()
    all_evs = db.query(Event).filter(Event.session_id == session_id).all()
    ev_desc: dict[str, str] = {e.id: e.description for e in all_evs}

    conflicts_payload = [
        {
            "conflict_type": c.conflict_type,
            "detail": c.detail,
            "event_a_description": ev_desc.get(c.event_a_id, "(unknown)"),
            "event_b_description": ev_desc.get(c.event_b_id, "(unknown)"),
            "resolution": c.resolution,
        }
        for c in conflicts
    ]

    # ── 4. Single Gemini call — retried on transient provider errors ─────────
    payload = {"events": events_payload, "conflicts": conflicts_payload}
    try:
        result = _call_with_retry(_summary_prompt, payload)
    except SummaryServiceBusyError:
        raise  # let router convert to HTTP 503
    except GeminiParseError as exc:
        raise RuntimeError(f"Summary LLM call failed to parse: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Summary LLM call failed: {exc}") from exc

    # ── 5. Validate: strip any event_ids the model invented ──────────────────
    valid_ids = {ev.id for ev in canonical}
    sections: list[SummarySectionOut] = []
    for raw_sec in result.get("sections", []):
        entries: list[SummarySectionEntryOut] = []
        for raw_entry in raw_sec.get("entries", []):
            clean_ids = [
                eid for eid in raw_entry.get("event_ids", []) if eid in valid_ids
            ]
            entries.append(
                SummarySectionEntryOut(
                    text=raw_entry.get("text", ""),
                    event_ids=clean_ids,
                )
            )
        if entries:
            sections.append(
                SummarySectionOut(
                    heading=raw_sec.get("heading", "Other"),
                    entries=entries,
                )
            )

    return SummaryOut(
        sections=sections,
        conflicts_note=result.get("conflicts_note", ""),
        data_quality_note=result.get("data_quality_note", ""),
        citations=citations,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
