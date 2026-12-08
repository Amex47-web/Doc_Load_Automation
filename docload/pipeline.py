"""End-to-end document processing: extract -> NER -> classify -> index -> summarise -> highlight -> store."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import classify, llm, storage, vector_store
from .config import get_settings
from .extract import extract_pdf
from .highlight import highlight_pdf
from .ner import Finding, extract_findings
from .text_utils import chunk_by_tokens, detect_language

log = logging.getLogger(__name__)


@dataclass
class PipelineOptions:
    classify: bool = True
    index: bool = True
    summarise: bool = True
    highlight: bool = True


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _findings_hint(findings: list[Finding], limit: int = 40) -> str:
    lines = [f"- {f.kind} on page {f.page}: {f.value}" for f in findings[:limit]]
    return "\n".join(lines)


def process_pdf(
    pdf_path: str | Path,
    source: str = "cli",
    sender: str | None = None,
    subject: str | None = None,
    options: PipelineOptions | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Process one PDF and store the result. Returns the stored document record.

    The same file (by content hash) is only processed once unless ``force``.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    get_settings().ensure_dirs()
    doc_id = file_hash(pdf_path)

    if not force:
        existing = storage.get_document(doc_id)
        if existing and existing["status"] == "done":
            log.info("%s already processed as %s (use --force to redo)", pdf_path.name, doc_id)
            existing["skipped"] = True
            return existing

    storage.start_document(doc_id, pdf_path.name, str(pdf_path.resolve()), source, sender, subject)
    try:
        result = _run(pdf_path, doc_id, options or PipelineOptions())
    except Exception as exc:
        log.exception("Processing failed for %s", pdf_path)
        storage.mark_failed(doc_id, f"{type(exc).__name__}: {exc}")
        raise
    storage.save_result(doc_id, result)
    return storage.get_document(doc_id) or result


def _run(pdf_path: Path, doc_id: str, options: PipelineOptions) -> dict[str, Any]:
    settings = get_settings()
    warnings: list[str] = []

    # 1. Text extraction (OCR only for pages without a text layer)
    pages = extract_pdf(str(pdf_path))
    full_text = " ".join(p.text for p in pages)
    if not full_text.strip():
        warnings.append("No text could be extracted (check Tesseract installation for scanned PDFs).")
    language = detect_language(full_text)

    # 2. Deadlines and amounts
    findings: list[Finding] = []
    for page in pages:
        if page.text:
            findings.extend(extract_findings(page.text, page.page_number))
    log.info("Found %d deadlines and %d amounts",
             sum(f.kind == "deadline" for f in findings), sum(f.kind == "financial" for f in findings))

    # 3. Chunking with the embedding model's tokenizer
    chunks: list[vector_store.Chunk] = []
    if options.classify or options.index:
        tokenizer = vector_store.get_chunk_tokenizer()
        limit = vector_store.chunk_token_limit()
        overlap = min(settings.chunk_overlap, limit // 4)
        for page in pages:
            if not page.text:
                continue
            for i, text in enumerate(chunk_by_tokens(page.text, tokenizer, limit, overlap)):
                chunks.append(vector_store.Chunk(doc_id, page.page_number, i, text, detect_language(text)))

    # 4. Department classification
    department, confidence, scores = "Unknown", None, {}
    if options.classify:
        if classify.is_available():
            result = classify.classify_chunks([c.text for c in chunks])
            department, confidence, scores = result.department, result.confidence, result.scores
        else:
            warnings.append("Department classifier model not available; department set to Unknown.")

    # 5. Vector index (for Q&A)
    indexed = False
    if options.index:
        if vector_store.is_configured():
            try:
                indexed = vector_store.index_chunks(chunks, pdf_path.name) > 0
            except Exception as exc:
                log.exception("Indexing failed")
                warnings.append(f"Indexing in Pinecone failed: {exc}")
        else:
            warnings.append("PINECONE_API_KEY not set; document not indexed, Q&A unavailable.")

    # 6. Summary
    summary, summary_md = None, None
    if options.summarise:
        if llm.is_configured():
            try:
                summary_obj = llm.summarise_document([(p.page_number, p.text) for p in pages],
                                                     _findings_hint(findings))
                summary = summary_obj.model_dump()
                summary_md = llm.summary_to_markdown(summary_obj)
            except Exception as exc:
                log.exception("Summary failed")
                warnings.append(f"Summary generation failed: {exc}")
        else:
            warnings.append("GEMINI_API_KEY not set; no summary generated.")

    # 7. Highlighted copy of the PDF
    highlighted = None
    if options.highlight and findings:
        out = settings.output_dir / f"{pdf_path.stem}_{doc_id[:8]}_highlighted.pdf"
        try:
            highlighted = highlight_pdf(pdf_path, findings, pages, out)
        except Exception as exc:
            log.exception("Highlighting failed")
            warnings.append(f"Highlighting failed: {exc}")

    for w in warnings:
        log.warning(w)

    return {
        "doc_id": doc_id,
        "filename": pdf_path.name,
        "page_count": len(pages),
        "language": language,
        "department": department,
        "confidence": confidence,
        "department_scores": scores,
        "summary": summary,
        "summary_markdown": summary_md,
        "findings": [f.to_dict() for f in findings],
        "highlighted_pdf": highlighted,
        "indexed": indexed,
        "warnings": warnings,
    }


def ask_question(question: str, doc_id: str | None = None, top_k: int | None = None) -> dict[str, Any]:
    """Answer a question from one document (or all indexed documents)."""
    if not question.strip():
        raise ValueError("Question is empty")
    hits = vector_store.search(question, doc_id=doc_id, top_k=top_k)
    filename = hits[0].filename if hits and doc_id else ""
    passages = [(f"Page {h.page}" if doc_id else f"{h.filename}, Page {h.page}", h.text) for h in hits]
    answer = llm.answer_question(question, passages, filename)
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {"doc_id": h.doc_id, "filename": h.filename, "page": h.page, "score": round(h.score, 4),
             "snippet": h.text[:300]}
            for h in hits
        ],
    }
