"""Text cleaning, language/script detection and chunking."""
from __future__ import annotations

import re
import unicodedata

# Malayalam Unicode block: U+0D00–U+0D7F
_MALAYALAM = re.compile(r"[ഀ-ൿ]")
_LATIN = re.compile(r"[A-Za-z]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise Unicode (NFC keeps Malayalam intact), drop control chars, collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def malayalam_ratio(text: str) -> float:
    """Share of letters that are Malayalam (0.0 – 1.0)."""
    ml = len(_MALAYALAM.findall(text))
    la = len(_LATIN.findall(text))
    total = ml + la
    return ml / total if total else 0.0


def has_malayalam(text: str) -> bool:
    return bool(_MALAYALAM.search(text))


def detect_language(text: str) -> str:
    """Return "ml", "en" or "mixed" from the script mix.

    Script counting is deterministic and works on short, bilingual text,
    unlike statistical detectors (langdetect) that pick one language per page.
    """
    ratio = malayalam_ratio(text)
    if ratio >= 0.6:
        return "ml"
    if ratio <= 0.1:
        return "en"
    return "mixed"


_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


def split_sentences(text: str) -> list[str]:
    """Light sentence splitter that also works for Malayalam text."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def chunk_by_tokens(text: str, tokenizer, max_tokens: int, overlap: int) -> list[str]:
    """Split text into overlapping windows of at most ``max_tokens`` tokens.

    Use the *embedding model's* tokenizer so no chunk is silently truncated
    when it is embedded.
    """
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    chunks: list[str] = []
    step = max_tokens - overlap
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + max_tokens]
        chunk = tokenizer.decode(window, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_tokens >= len(token_ids):
            break
    return chunks
