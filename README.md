# MediTrace

**AI-assisted medical history intake.** MediTrace interviews a patient by voice or text, reads their old paperwork (typed reports and photos of handwritten prescriptions), and fuses everything into one chronological, conflict-flagged timeline that a junior doctor can review in minutes.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini%202.5%20Flash-4285F4?logo=googlegemini&logoColor=white)
![SQLite](https://img.shields.io/badge/DB-SQLite-003B57?logo=sqlite&logoColor=white)
[![CI](https://github.com/atomicdecay314/MediTrace/actions/workflows/ci.yml/badge.svg)](https://github.com/atomicdecay314/MediTrace/actions/workflows/ci.yml)

> ⚠️ **Research / portfolio prototype.** Not a medical device and not for clinical use. Use synthetic patient data only.

---

## The problem

Before a consultation, a doctor needs the patient's history — conditions, medications, surgeries, allergies — but it's scattered across what the patient remembers, a stack of discharge summaries, and barely legible prescriptions. These sources often **disagree** (a different dose, a different year), and reconciling them by hand is slow and error-prone.

## What MediTrace does

| Stage | What happens |
|---|---|
| **1. Adaptive interview** | A conversational agent works through 7 required topics (chief complaint, chronic conditions, medications, surgeries, hospitalizations, allergies, family history), tracking coverage per topic and following up on vague answers. Works by **text or voice** (browser mic → Groq Whisper). |
| **2. Document ingestion** | Upload typed PDFs or photos of handwritten prescriptions. Typed PDFs use the text layer (`pdfplumber`) with OCR fallback for scans; images are auto-oriented and contrast-enhanced, then read by Gemini with legibility-aware confidence. |
| **3. Event extraction** | Every source is converted into structured events (diagnosis, medication, procedure, lab, allergy, …) with normalized dates, date precision, a confidence score and the **exact source snippet** it came from. |
| **4. Timeline fusion** | Events are clustered deterministically (normalized drug/diagnosis keys + date buckets), then each cluster is merged by the LLM using a **source trust hierarchy** (typed doc > handwritten > interview — except "is this still ongoing?", where the patient wins). |
| **5. Conflict flagging** | Date, dose/value mismatches and outright contradictions are recorded as conflicts with a one-line, actionable explanation. A cross-cluster pass catches contradictions between different events. |
| **6. Doctor review UI** | Chronological timeline with confidence badges, provenance (click an event to see every source that contributed to it), inline manual edits, and conflict resolution. Dark clinical theme with a light-mode toggle. |
| **7. Clinical summary** | One click generates a doctor-facing narrative grouped into sections (e.g. Active Conditions, Medications), where **every claim is cited** back to the events and source snippets it came from, and unresolved conflicts are called out. |

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        V[🎙️ Voice] -->|Groq Whisper| T[Transcript]
        X[⌨️ Text] --> T
        P[📄 Typed PDF] -->|pdfplumber / OCR| D[Document text]
        H[📷 Handwritten Rx] -->|preprocess + Gemini vision| D
    end

    T --> I[Interview agent<br/>coverage map + follow-ups]
    I --> E[Event extractor]
    D --> E
    E -->|events + snippets<br/>+ normalized dates| DB[(SQLite)]
    DB --> F[Fusion engine<br/>cluster → LLM merge<br/>→ contradiction pass]
    F -->|canonical events<br/>+ conflicts| DB
    DB --> UI[Doctor review UI]
    DB --> S[Clinical summary<br/>cited narrative]
    S --> UI
```

**Data model** — five tables: `Patient` → `Session` → `RawSource` (each interview/document) → `Event` (extracted facts, with `cluster_id`, `is_canonical`, `source_snippet`) and `Conflict` (pairs of events + type + resolution).

## Tech stack

- **Backend:** Python 3.11+ · FastAPI · SQLAlchemy 2.0 · SQLite · Pydantic v2
- **AI:** Google Gemini 2.5 Flash (interview, OCR, extraction, fusion) · Groq Whisper (speech-to-text)
- **Documents:** pdfplumber · pdf2image · Pillow
- **Frontend:** single-page vanilla HTML/CSS/JS (no build step)
- **Reliability:** JSON-mode responses with automatic repair, retry with backoff on transient Gemini 503s, per-turn extraction failure badges with one-click retry

## Getting started

### Prerequisites

- Python 3.11 or newer
- [Poppler](https://poppler.freedesktop.org/) (needed by `pdf2image` for scanned PDFs)
  - macOS: `brew install poppler` · Ubuntu: `sudo apt install poppler-utils` · Windows: download a release and add `bin/` to `PATH`
- API keys: [Google AI Studio](https://aistudio.google.com/apikey) (Gemini) and [Groq](https://console.groq.com/keys) (Whisper, only for voice)

### Setup

```bash
git clone https://github.com/atomicdecay314/MediTrace.git
cd MediTrace

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then fill in your API keys
uvicorn main:app --reload
```

Open **http://localhost:8000** for the app, or **http://localhost:8000/docs** for the interactive API docs.

The SQLite database (`meditrace.db`) is created automatically on first run, and older databases are migrated in place.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Required for interview, OCR, extraction, fusion |
| `GROQ_API_KEY` | — | Required for voice input only |
| `DATABASE_URL` | `sqlite:///./meditrace.db` | SQLAlchemy connection string |
| `MAX_PDF_MB` | `20` | Upload size limit |
| `UPLOAD_DIR` | `./uploads` | Where uploaded files are stored |

## Usage walkthrough

1. **New patient** — enter name, age and sex to open a session.
2. **Interview** — chat or hold the mic button. The coverage panel shows which of the 7 topics are done.
3. **Upload documents** — drop in PDFs or prescription photos; each is processed in the background.
4. **Generate timeline** — MediTrace extracts, de-duplicates and fuses all events.
5. **Review** — check low-confidence items, open provenance to see the source text, fix anything by hand, and resolve flagged conflicts.

## API overview

All endpoints are under `/api`. Full schemas at `/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/patients` | List patients |
| `POST` | `/sessions` | Create a session (optionally with a new patient) |
| `GET` | `/sessions/{id}` | Session state, transcript, counts |
| `POST` | `/sessions/{id}/interview/turn` | Send a text answer, get the next question |
| `POST` | `/sessions/{id}/interview/voice-turn` | Same, with an audio clip |
| `POST` | `/sessions/{id}/interview/retry-extraction` | Retry a failed per-turn extraction |
| `POST` | `/sessions/{id}/interview/complete` | End the interview |
| `POST` | `/sessions/{id}/documents` | Upload a PDF / image (processed async) |
| `GET` | `/sessions/{id}/documents[/{source_id}]` | Document list / OCR detail |
| `POST` | `/sessions/{id}/events/extract` | Extract events from all sources |
| `GET` | `/sessions/{id}/events` | List events |
| `PATCH` | `/sessions/{id}/events/{event_id}` | Manually edit an event |
| `POST` | `/sessions/{id}/timeline/generate` | Run fusion + conflict detection |
| `GET` | `/sessions/{id}/timeline` | Fused timeline with conflicts |
| `PATCH` | `/sessions/{id}/conflicts/{conflict_id}` | Resolve a conflict |
| `GET` | `/sessions/{id}/events/{event_id}/provenance` | Every source event merged into this one |
| `GET` | `/sessions/{id}/summary` | Cited clinical summary of the timeline |

## Project structure

```
MediTrace/
├── main.py              # App factory, startup migrations, static frontend
├── config.py            # Settings loaded from .env
├── database.py          # SQLAlchemy engine/session
├── models.py            # Patient, Session, RawSource, Event, Conflict
├── schemas.py           # Pydantic request/response models
├── routers/             # sessions, patients, interview, documents, timeline
├── services/
│   ├── interviewer.py   # Topic-coverage interview agent
│   ├── whisper_client.py
│   ├── doc_pipeline.py  # PDF text layer, OCR, image preprocessing
│   ├── extractor.py     # Source → structured events (+ retry/backoff)
│   ├── dates.py         # Messy clinical date normalization
│   ├── fusion.py        # Clustering, LLM merge, conflict detection
│   ├── provenance.py    # Walks a fused cluster back to its sources
│   ├── summary.py       # Cited clinical summary generation
│   └── gemini_client.py # JSON-mode client with repair
├── prompts/             # All LLM prompts as plain text
├── static/index.html    # Doctor-facing single-page UI
└── tests/               # pytest suite (date normalization)
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The 43 tests cover the date normalizer, which handles what actually shows up on clinical paperwork and in patient answers — `16 Jun 26 05:03 PM`, `5.11.2023`, `early 2020`, `last March`, `3 months ago`, `when I was a teenager` (using the patient's age) — and records a date range plus a precision level (`exact`, `month`, `year`, `approx`, `unknown`). Tests run without any API keys.

Development was verified end-to-end against synthetic patients (e.g. a diabetic patient with conflicting prescription doses across sources) built with generated PDFs.

## Design decisions

- **Deterministic clustering before the LLM.** Grouping candidates with normalized keys keeps LLM calls small, cheap and auditable; the model only merges what the algorithm already thinks is the same event, and can split out mismatches.
- **Trust hierarchy with one exception.** Documents win on dates and doses; the patient wins on whether something is *current*, because an old prescription doesn't prove present use.
- **Provenance everywhere.** Every event stores the snippet it was extracted from, and the summary cites events rather than free text, so a doctor can verify any line in seconds instead of trusting the model.
- **Never invent.** Prompts forbid fabricating dates or values; unknown dates keep the widest supported range with lowered confidence.

## Roadmap

- [ ] Generalized adaptive follow-up questions across every interview topic
- [ ] Extend the test suite to fusion clustering and extraction parsing
- [ ] Docker image for one-command setup

## Acknowledgements

Built as a mentored internship project at Quandle Labs Limited (Choppr), 2026.
