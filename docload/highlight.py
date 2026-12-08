"""Highlight extracted deadlines and amounts in a copy of the PDF."""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path

import pymupdf

from .extract import OcrWord, PageText
from .ner import Finding

log = logging.getLogger(__name__)

COLORS = {
    "deadline": (1.0, 0.85, 0.0),  # amber
    "financial": (0.55, 0.9, 0.55),  # green
}

_PUNCT = re.compile(r"^[^\w₹$€]+|[^\w]+$")


def _norm(token: str) -> str:
    return _PUNCT.sub("", token).lower()


def _ocr_rects(words: list[OcrWord], value: str) -> list[pymupdf.Rect]:
    """Find consecutive OCR words matching ``value`` and return their combined boxes."""
    target = [_norm(t) for t in value.split() if _norm(t)]
    if not target:
        return []
    tokens = [_norm(w.text) for w in words]
    rects = []
    n = len(target)
    for i in range(len(tokens) - n + 1):
        if tokens[i : i + n] == target:
            rect = pymupdf.Rect(words[i].rect)
            for w in words[i + 1 : i + n]:
                rect |= pymupdf.Rect(w.rect)
            rects.append(rect)
    return rects


def highlight_pdf(pdf_path: str | Path, findings: list[Finding], pages: list[PageText], output_path: str | Path) -> str:
    by_page: dict[int, list[Finding]] = defaultdict(list)
    for f in findings:
        by_page[f.page].append(f)
    page_text = {p.page_number: p for p in pages}

    count = 0
    with pymupdf.open(pdf_path) as doc:
        for page_number, items in by_page.items():
            page = doc[page_number - 1]
            info = page_text.get(page_number)
            for f in items:
                rects = list(page.search_for(f.value))
                if not rects and info and info.used_ocr:
                    # OCR boxes are in rendered (rotated) space; map back to page space.
                    rects = [r * page.derotation_matrix for r in _ocr_rects(info.ocr_words, f.value)]
                for rect in rects:
                    annot = page.add_highlight_annot(rect)
                    annot.set_colors(stroke=COLORS.get(f.kind, COLORS["deadline"]))
                    label = "Deadline" if f.kind == "deadline" else "Amount"
                    detail = f" ({f.date_iso})" if f.date_iso else ""
                    annot.set_info(title=label, content=f"{label}: {f.value}{detail}")
                    annot.update()
                    count += 1
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path), garbage=3, deflate=True)
    log.info("Added %d highlights -> %s", count, output_path)
    return str(output_path)
