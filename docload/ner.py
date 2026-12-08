"""Deadline and financial-amount extraction for English and Malayalam text.

English uses spaCy entities plus regex. Malayalam uses patterns: the IndicNER
model previously used only tags PER/LOC/ORG, so it never found dates or money.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from functools import lru_cache

from .config import get_settings
from .text_utils import has_malayalam, split_sentences

log = logging.getLogger(__name__)


@dataclass
class Finding:
    kind: str  # "deadline" | "financial"
    value: str  # the date or amount as written, used for highlighting
    context: str  # the sentence it appeared in
    page: int
    lang: str  # "en" | "ml"
    date_iso: str | None = None  # normalised date for deadlines, when parseable

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------- patterns
DEADLINE_KEYWORDS_EN = [
    "deadline", "due", "due date", "due on", "expires", "expiry", "submission", "submit by", "submitted by",
    "last date", "cut-off date", "cutoff date", "closing date", "final date", "end date",
    "last date for submission", "due for submission", "to be submitted by", "bid submission end date",
    "tender submission date", "online submission deadline", "closing time for submission",
    "application deadline", "application closing date", "last date for applying", "proposal due date",
    "proposal submission deadline", "rfp submission date", "eoi submission date",
    "tender closing date", "bid closing date", "last date of receipt of bids", "last date of receipt of tenders",
    "shall not be accepted after", "no application will be entertained after", "valid till", "valid until",
    "to reach by", "on or before", "not later than", "no later than", "time limit for submission",
    "period ends on", "bid end date/time", "bid end date", "complete by", "completed by",
]

DEADLINE_KEYWORDS_ML = [
    "അവസാന തീയതി", "അവസാന തിയതി", "അവസാന ദിവസം", "അവസാന തീയ്യതി", "സമയപരിധി", "കാലാവധി",
    "മുമ്പ്", "മുൻപ്", "മുമ്പായി", "മുൻപായി", "വരെ", "ഇതിനകം",
    "സമർപ്പിക്കേണ്ട", "നൽകേണ്ട", "അടയ്ക്കേണ്ട", "ഒടുക്കേണ്ട", "പൂർത്തിയാക്കേണ്ട",
]

ML_MONTHS = {
    "ജനുവരി": "January", "ഫെബ്രുവരി": "February", "മാർച്ച്": "March", "ഏപ്രിൽ": "April",
    "മേയ്": "May", "മെയ്": "May", "ജൂൺ": "June", "ജൂലൈ": "July", "ആഗസ്റ്റ്": "August",
    "ഓഗസ്റ്റ്": "August", "സെപ്റ്റംബർ": "September", "ഒക്ടോബർ": "October", "നവംബർ": "November",
    "ഡിസംബർ": "December",
}

# Old-style chillu letters are encoded as consonant + virama + ZWJ.
_CHILLU = {"ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്"}


def _chillu_tolerant(word: str) -> str:
    out = []
    for ch in word:
        if ch in _CHILLU:
            out.append(f"(?:{ch}|{_CHILLU[ch]}‍?)")
        else:
            out.append(re.escape(ch))
    return "".join(out)


_ML_MONTH_ALT = "|".join(_chillu_tolerant(m) for m in sorted(ML_MONTHS, key=len, reverse=True))

NUMERIC_DATE = re.compile(r"(?<!\d)\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?(?!\d)")
ML_DATE = re.compile(
    rf"(?:(?<!\d)\d{{1,2}}\s*(?:{_ML_MONTH_ALT})(?:\s*,?\s*\d{{4}})?)|(?:(?:{_ML_MONTH_ALT})\s*\d{{1,2}}(?!\d)(?:\s*,?\s*\d{{4}})?)"
)

_AMOUNT = r"\d[\d,]*(?:\.\d+)?"
_SCALE_EN = r"(?:lakhs?|lacs?|crores?|cr\.?|million|billion|thousand)"
MONEY_EN = re.compile(
    rf"(?:(?:₹|\bRs\.?|\bINR|\$|USD|€)\s?{_AMOUNT}(?:\s?{_SCALE_EN})?(?:\s?(?:/-|only))?)"
    rf"|(?:(?<![\w.]){_AMOUNT}\s?(?:lakhs?|lacs?|crores?)\b(?:\s?(?:rupees|rs\.?))?)"
    rf"|(?:(?<![\w.]){_AMOUNT}\s?(?:rupees|/-))",
    re.IGNORECASE,
)
_ML_MONEY_WORDS = "|".join(_chillu_tolerant(w) for w in ["രൂപ", "ലക്ഷം", "കോടി"])
MONEY_ML = re.compile(rf"(?:₹|\bRs\.?)?\s?{_AMOUNT}\s*(?:(?:{_ML_MONEY_WORDS})\s*)+")


_EN_MONTH = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
    r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)
_CURRENCY_HINT = re.compile(r"₹|\bRs\b|\bRs\.|\bINR\b|rupee|lakh|\blacs?\b|crore|\$|\bUSD\b|€|\bEUR\b", re.IGNORECASE)


def is_calendar_date(text: str) -> bool:
    """True for "20-02-2025" or "5 March 2025"; False for "90 days", "14 4", "annual"."""
    if NUMERIC_DATE.search(text) or ML_DATE.search(text):
        return True
    return bool(_EN_MONTH.search(text) and re.search(r"\d", text))


def is_currency_amount(text: str) -> bool:
    """spaCy tags "75 marks" as MONEY (Deutsche Mark); require a currency hint."""
    return bool(_CURRENCY_HINT.search(text) and re.search(r"\d", text))


# ---------------------------------------------------------------- helpers
@lru_cache(maxsize=1)
def get_nlp():
    import spacy

    name = get_settings().spacy_model
    try:
        return spacy.load(name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{name}' is not installed. Run: python -m spacy download {name}"
        ) from exc


@lru_cache(maxsize=1)
def _deadline_matcher():
    from spacy.matcher import PhraseMatcher

    nlp = get_nlp()
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("DEADLINE", [nlp.make_doc(k) for k in DEADLINE_KEYWORDS_EN])
    return matcher


def normalise_date(value: str) -> str | None:
    """Best-effort ISO date (YYYY-MM-DD) for a date string, Malayalam months included."""
    try:
        import dateparser
    except ImportError:  # optional dependency
        return None
    text = value
    for ml, en in ML_MONTHS.items():
        text = re.sub(_chillu_tolerant(ml), f" {en} ", text)
    text = re.sub(r"\s+", " ", text).strip()
    parsed = dateparser.parse(
        text,
        languages=["en"],
        settings={
            "DATE_ORDER": "DMY",
            "PREFER_DAY_OF_MONTH": "first",
            "REQUIRE_PARTS": ["day", "month"],
            "PARSERS": ["custom-formats", "absolute-time"],
        },
    )
    return parsed.date().isoformat() if parsed else None


def _norm_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _dedupe(findings: list[Finding]) -> list[Finding]:
    seen: set[tuple[str, str, int]] = set()
    unique = []
    for f in findings:
        key = (f.kind, _norm_value(f.value), f.page)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    # "Rs.50,00,000" inside "Rs.50,00,000 (Rupees Fifty Lakh" -> keep only the longer one
    return [
        f for f in unique
        if not any(
            g is not f and g.kind == f.kind and g.page == f.page and g.context == f.context
            and _norm_value(f.value) in _norm_value(g.value) and len(g.value) > len(f.value)
            for g in unique
        )
    ]


# ---------------------------------------------------------------- English
def extract_en(text: str, page: int) -> list[Finding]:
    nlp = get_nlp()
    doc = nlp(text)
    keyword_spans = [doc[s:e] for _, s, e in _deadline_matcher()(doc)]

    date_spans = [ent for ent in doc.ents if ent.label_ == "DATE" and is_calendar_date(ent.text)]
    for m in NUMERIC_DATE.finditer(text):
        span = doc.char_span(m.start(), m.end(), alignment_mode="expand")
        if span is not None:
            date_spans.append(span)

    findings: list[Finding] = []
    for span in date_spans:
        sent = span.sent
        near_keyword = any(
            k.sent == sent and min(abs(k.start - span.end), abs(span.start - k.end)) <= 12 for k in keyword_spans
        )
        if near_keyword:
            value = span.text.strip()
            findings.append(Finding("deadline", value, sent.text.strip(), page, "en", normalise_date(value)))

    money_spans = [ent for ent in doc.ents if ent.label_ == "MONEY" and is_currency_amount(ent.text)]
    for m in MONEY_EN.finditer(text):
        span = doc.char_span(m.start(), m.end(), alignment_mode="expand")
        if span is not None:
            money_spans.append(span)
    for span in money_spans:
        findings.append(Finding("financial", span.text.strip(), span.sent.text.strip(), page, "en"))
    return findings


# --------------------------------------------------------------- Malayalam
_ML_KEYWORD_RE = re.compile("|".join(_chillu_tolerant(k) for k in DEADLINE_KEYWORDS_ML))


def extract_ml(text: str, page: int) -> list[Finding]:
    findings: list[Finding] = []
    for sentence in split_sentences(text):
        if not has_malayalam(sentence):
            continue
        is_deadline_sentence = bool(_ML_KEYWORD_RE.search(sentence))
        if is_deadline_sentence:
            for m in list(ML_DATE.finditer(sentence)) + list(NUMERIC_DATE.finditer(sentence)):
                value = m.group().strip()
                findings.append(Finding("deadline", value, sentence, page, "ml", normalise_date(value)))
        for m in MONEY_ML.finditer(sentence):
            findings.append(Finding("financial", m.group().strip(), sentence, page, "ml"))
    return findings


# --------------------------------------------------------------- public API
def extract_findings(text: str, page: int) -> list[Finding]:
    """Extract deadlines and amounts from one page of (possibly bilingual) text."""
    findings: list[Finding] = []
    if re.search(r"[A-Za-z]", text):
        findings.extend(extract_en(text, page))
    if has_malayalam(text):
        findings.extend(extract_ml(text, page))
    return _dedupe(findings)
