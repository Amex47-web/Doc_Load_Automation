"""Summaries and question answering with Gemini (google-genai SDK)."""
from __future__ import annotations

import json
import logging
from functools import lru_cache

from pydantic import BaseModel, Field

from .config import get_settings
from .retry import with_retry
from .text_utils import detect_language

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    pass


# ------------------------------------------------------------ schemas
class Point(BaseModel):
    point: str = Field(description="One concise, actionable statement")
    pages: list[int] = Field(default_factory=list, description="Source page numbers")


class Summary(BaseModel):
    overview: str = Field(description="2-4 sentence overview of the main operations and activities")
    urgent_actions: list[Point] = Field(default_factory=list, description="Critical urgent tasks and immediate deadlines")
    compliance: list[Point] = Field(default_factory=list, description="Compliance and regulatory highlights")
    coordination: list[Point] = Field(default_factory=list, description="Departmental responsibilities and coordination needs")
    other_highlights: list[Point] = Field(
        default_factory=list, description="Safety, staffing, procurement and strategic initiatives"
    )


SECTION_TITLES = {
    "urgent_actions": "Critical urgent tasks and deadlines",
    "compliance": "Compliance and regulatory highlights",
    "coordination": "Departmental responsibilities and coordination",
    "other_highlights": "Safety, staffing, procurement and strategy",
}

SUMMARY_SYSTEM = (
    "You are an expert organizational analyst for a metro rail organization. Produce a brief, actionable summary "
    "for department heads: what they must act on, critical deadlines, compliance obligations and cross-department "
    "coordination. Use ONLY the provided document text; never invent facts, dates or amounts. Cite the page "
    "numbers (shown as [Page N]) each point comes from. Leave a section empty if the document has nothing for it."
)

LANGUAGE_RULE = {
    "en": "Write the summary in English.",
    "ml": "Write the summary in Malayalam, keeping technical terms, names, dates and amounts in English.",
    "mixed": "Write the summary in English, and add Malayalam translations for the urgent actions.",
}

QNA_SYSTEM = (
    "You answer questions about an organization's documents using ONLY the context passages provided. "
    "Cite sources exactly as labelled in the context, e.g. [Page N]. If the context does not contain the answer, say that the documents do not contain "
    "this information. Do not guess. Answer in the same language as the question."
)


# ------------------------------------------------------------ client
def is_configured() -> bool:
    return bool(get_settings().gemini_api_key)


@lru_cache(maxsize=1)
def _client():
    key = get_settings().gemini_api_key
    if not key:
        raise LLMUnavailable("GEMINI_API_KEY is not set")
    from google import genai

    return genai.Client(api_key=key)


def _generate(system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
    from google.genai import types

    settings = get_settings()
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        max_output_tokens=settings.gemini_max_output_tokens,
    )
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_schema = schema

    response = with_retry(
        lambda: _client().models.generate_content(model=settings.gemini_model, contents=prompt, config=config),
        "Gemini request",
    )
    text = response.text or ""
    if not text.strip():
        raise LLMUnavailable(f"Gemini returned an empty response (finish reason: {_finish_reason(response)})")
    return text


def _finish_reason(response) -> str:
    try:
        return str(response.candidates[0].finish_reason)
    except Exception:
        return "unknown"


# ------------------------------------------------------------ summary
def _format_pages(pages: list[tuple[int, str]]) -> str:
    return "\n\n".join(f"[Page {n}]\n{text}" for n, text in pages if text)


def _summarise_text(document_text: str, lang: str, hints: str = "") -> Summary:
    prompt = f"{LANGUAGE_RULE[lang]}\n\n"
    if hints:
        prompt += f"Automatically extracted deadlines and amounts (verify against the text):\n{hints}\n\n"
    prompt += f"Document:\n{document_text}"
    raw = _generate(SUMMARY_SYSTEM, prompt, schema=Summary)
    return Summary.model_validate_json(raw)


def summarise_document(pages: list[tuple[int, str]], hints: str = "") -> Summary:
    """Summarise a whole document. ``pages`` is [(page_number, text), ...].

    Short documents go to Gemini in one request. Long ones are summarised in
    page groups first, then those partial summaries are merged.
    """
    settings = get_settings()
    full = _format_pages(pages)
    lang = detect_language(full)
    if len(full) <= settings.summary_single_pass_chars:
        return _summarise_text(full, lang, hints)

    # Map: summarise groups of pages that each fit in one request.
    groups: list[list[tuple[int, str]]] = [[]]
    size = 0
    for page in pages:
        if size + len(page[1]) > settings.summary_single_pass_chars and groups[-1]:
            groups.append([])
            size = 0
        groups[-1].append(page)
        size += len(page[1])
    log.info("Long document: summarising in %d parts", len(groups))
    partials = [_summarise_text(_format_pages(g), lang) for g in groups]

    # Reduce: merge the partial summaries.
    merged = "\n\n".join(f"Part {i + 1} summary (JSON):\n{p.model_dump_json()}" for i, p in enumerate(partials))
    prompt = (
        f"{LANGUAGE_RULE[lang]}\n\nThese are summaries of consecutive parts of one document. Merge them into a "
        f"single summary, removing duplicates and keeping page citations.\n\n{merged}"
    )
    return Summary.model_validate_json(_generate(SUMMARY_SYSTEM, prompt, schema=Summary))


def summary_to_markdown(summary: Summary | dict) -> str:
    data = summary.model_dump() if isinstance(summary, Summary) else summary
    lines = ["**Overview**", data.get("overview", ""), ""]
    for key, title in SECTION_TITLES.items():
        items = data.get(key) or []
        if not items:
            continue
        lines.append(f"**{title}**")
        for item in items:
            pages = item.get("pages") or []
            cite = f" (p. {', '.join(map(str, pages))})" if pages else ""
            lines.append(f"- {item.get('point', '')}{cite}")
        lines.append("")
    return "\n".join(lines).strip()


# ------------------------------------------------------------ Q&A
def answer_question(question: str, passages: list[tuple[str, str]], filename: str = "") -> str:
    """``passages`` is [(label, text), ...] where label is e.g. "Page 3" or "report.pdf, Page 3"."""
    if not passages:
        return "The documents do not contain information relevant to this question."
    context = "\n\n".join(f"[{label}] {text}" for label, text in passages)
    source = f" from '{filename}'" if filename else ""
    answer_lang = {"en": "English", "ml": "Malayalam"}.get(detect_language(question), "the language of the question")
    prompt = (
        f"Context passages{source}:\n{context}\n\nQuestion: {question}\n\n"
        f"Answer in {answer_lang}, even if the context is in another language."
    )
    return _generate(QNA_SYSTEM, prompt).strip()


def summary_from_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
