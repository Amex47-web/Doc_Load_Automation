"""REST API (FastAPI) and a minimal dashboard.

Run with:  python -m docload serve   (then open http://127.0.0.1:8000)
"""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from . import classify, llm, routing, storage, vector_store
from .config import get_settings
from .email_ingest import safe_filename
from .pipeline import ask_question, process_pdf

log = logging.getLogger(__name__)
app = FastAPI(title="Doc Load Automation", version="2.0")

# Models are large and CPU-bound: process one document at a time.
_process_lock = threading.Lock()
STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None


def _process_in_background(path: Path, route: bool, force: bool) -> None:
    with _process_lock:
        try:
            doc = process_pdf(path, source="api", force=force)
            if route and not doc.get("skipped"):
                routing.route_document(doc)
        except Exception:
            log.exception("Background processing failed for %s", path.name)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "gemini_configured": llm.is_configured(),
        "pinecone_configured": vector_store.is_configured(),
        "classifier_model": Path(get_settings().classifier_model).name,
        "routes_configured": sorted(get_settings().department_routes),
    }


@app.get("/health/classifier")
def classifier_health() -> dict:
    return {"available": classify.is_available()}


@app.post("/documents", status_code=202)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    route: bool = Query(False, description="Email the result to the department"),
    force: bool = Query(False, description="Reprocess even if already processed"),
) -> dict:
    settings = get_settings()
    data = await file.read()
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "Only PDF files are supported")
    if len(data) > settings.max_attachment_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_attachment_mb} MB")

    doc_id = hashlib.sha256(data).hexdigest()[:16]  # same as pipeline.file_hash
    existing = storage.get_document(doc_id)
    if existing and existing["status"] in ("done", "processing") and not force:
        return {"doc_id": doc_id, "status": existing["status"], "already_exists": True}

    settings.ensure_dirs()
    path = settings.uploads_dir / safe_filename(file.filename, data)
    path.write_bytes(data)
    storage.start_document(doc_id, file.filename or path.name, str(path), "api")
    background.add_task(_process_in_background, path, route, force)
    return {"doc_id": doc_id, "status": "processing"}


@app.get("/documents")
def list_documents(department: str | None = None, status: str | None = None,
                   limit: int = Query(100, le=1000)) -> list[dict]:
    return storage.list_documents(department=department, status=status, limit=limit)


def _get_or_404(doc_id: str) -> dict:
    doc = storage.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    return _get_or_404(doc_id)


@app.get("/documents/{doc_id}/highlighted")
def get_highlighted(doc_id: str) -> FileResponse:
    doc = _get_or_404(doc_id)
    path = doc.get("highlighted_path")
    if not path or not Path(path).is_file():
        raise HTTPException(404, "No highlighted PDF for this document")
    return FileResponse(path, media_type="application/pdf", filename=Path(path).name)


@app.get("/documents/{doc_id}/original")
def get_original(doc_id: str) -> FileResponse:
    doc = _get_or_404(doc_id)
    if not Path(doc["stored_path"]).is_file():
        raise HTTPException(404, "Original file no longer available")
    return FileResponse(doc["stored_path"], media_type="application/pdf", filename=doc["filename"])


@app.post("/documents/{doc_id}/ask")
def ask_document(doc_id: str, body: AskRequest) -> dict:
    doc = _get_or_404(doc_id)
    if not doc.get("indexed"):
        raise HTTPException(409, "This document is not indexed (check PINECONE_API_KEY)")
    return _ask(body, doc_id)


@app.post("/ask")
def ask_all(body: AskRequest) -> dict:
    return _ask(body, None)


def _ask(body: AskRequest, doc_id: str | None) -> dict:
    if not (vector_store.is_configured() and llm.is_configured()):
        raise HTTPException(503, "Q&A needs PINECONE_API_KEY and GEMINI_API_KEY")
    try:
        return ask_question(body.question, doc_id=doc_id, top_k=body.top_k)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/deadlines")
def deadlines(days: int = Query(30, ge=1, le=365), department: str | None = None) -> list[dict]:
    return storage.upcoming_deadlines(days=days, department=department)


@app.post("/documents/{doc_id}/route")
def route(doc_id: str) -> dict:
    doc = _get_or_404(doc_id)
    if doc["status"] != "done":
        raise HTTPException(409, "Document has not finished processing")
    return {"routed_to": routing.route_document(doc)}
