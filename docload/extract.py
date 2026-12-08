"""PDF text extraction with OCR only where it is needed."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output

from .config import get_settings
from .text_utils import clean_text

log = logging.getLogger(__name__)


@dataclass
class OcrWord:
    text: str
    rect: tuple[float, float, float, float]  # PDF coordinates (points)


@dataclass
class PageText:
    page_number: int  # 1-based
    text: str
    used_ocr: bool = False
    ocr_words: list[OcrWord] = field(default_factory=list)


@lru_cache(maxsize=1)
def _ocr_langs() -> str:
    """Requested OCR languages, minus any whose Tesseract data is not installed."""
    settings = get_settings()
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    requested = [lang for lang in settings.ocr_langs.split("+") if lang]
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # tesseract missing entirely
        log.error("Tesseract is not available (%s); scanned pages cannot be read.", exc)
        return ""
    missing = [lang for lang in requested if lang not in available]
    if missing:
        log.warning("Tesseract language data not installed: %s (OCR will skip them)", ", ".join(missing))
    usable = [lang for lang in requested if lang in available]
    return "+".join(usable)


def _ocr_page(page: pymupdf.Page) -> tuple[str, list[OcrWord]]:
    langs = _ocr_langs()
    if not langs:
        return "", []
    dpi = get_settings().ocr_dpi
    pix = page.get_pixmap(dpi=dpi)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    data = pytesseract.image_to_data(image, lang=langs, output_type=Output.DICT)

    scale = 72.0 / dpi  # pixels -> PDF points
    words: list[OcrWord] = []
    lines: dict[tuple[int, int, int], list[str]] = {}
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        if not word or float(data["conf"][i]) < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(OcrWord(word, (x * scale, y * scale, (x + w) * scale, (y + h) * scale)))
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    text = "\n".join(" ".join(ws) for ws in lines.values())
    return text, words


# A Malayalam word can never start with a dependent vowel sign, and never
# contains ASCII symbols. Both appear when a PDF font has a broken Unicode map
# (common in Kerala government documents), e.g. "േകരള" or "അംഗീകരി$".
_ML_WORD = re.compile(r"\S*[\u0D00-\u0D7F]\S*")
_STARTS_WITH_SIGN = re.compile(r"^[\u0D3E-\u0D4C\u0D57\u0D02\u0D03]")
_ML_NEXT_TO_JUNK = re.compile(r"[\u0D00-\u0D7F][$&*+<>;'A-Z\\^@#=|~`!%]|[$&*+<>;'A-Z\\^@#=|~`!%][\u0D00-\u0D7F]")


def malayalam_layer_is_garbled(text: str, threshold: float = 0.1) -> bool:
    words = _ML_WORD.findall(text)
    if len(words) < 5:
        return False
    bad = sum(1 for w in words if _STARTS_WITH_SIGN.match(w) or _ML_NEXT_TO_JUNK.search(w))
    return bad / len(words) > threshold


def _drop_repeated_lines(text: str) -> str:
    """Fake-bold PDFs draw each line twice; keep one copy."""
    out: list[str] = []
    for line in text.splitlines():
        if not out or line.strip() != out[-1].strip() or not line.strip():
            out.append(line)
    return "\n".join(out)


def extract_page(page: pymupdf.Page, page_number: int) -> PageText:
    native = _drop_repeated_lines(page.get_text("text") or "")
    has_text = len(native.strip()) >= get_settings().ocr_min_text_chars
    garbled = has_text and malayalam_layer_is_garbled(native)
    if has_text and not garbled:
        return PageText(page_number, clean_text(native))

    # Scanned page, or a text layer that cannot be trusted: OCR the whole page.
    try:
        ocr_text, words = _ocr_page(page)
    except Exception as exc:
        log.warning("OCR failed on page %d: %s", page_number, exc)
        return PageText(page_number, clean_text(native))
    if garbled:
        log.info("Page %d has a corrupt Malayalam text layer; using OCR instead", page_number)
        text = clean_text(ocr_text) or clean_text(native)
    else:
        text = clean_text(f"{native} {ocr_text}")
    return PageText(page_number, text, used_ocr=bool(words), ocr_words=words)


def extract_pdf(pdf_path: str) -> list[PageText]:
    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            pages.append(extract_page(page, number))
    ocr_count = sum(p.used_ocr for p in pages)
    log.info("Extracted %d pages (%d via OCR) from %s", len(pages), ocr_count, pdf_path)
    return pages
