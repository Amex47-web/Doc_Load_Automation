"""Central configuration.

Every setting comes from environment variables (loaded from the project's
.env file), so nothing machine-specific is hardcoded. See .env.example.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Used when the classifier's config.json only has generic labels (LABEL_0...).
# Order must match the label ids the model was fine-tuned with.
DEFAULT_DEPARTMENTS = ["Engineering", "Finance", "HR", "Maintenance", "Operations"]


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    return int(value) if value is not None else default


def _env_path(name: str, default: Path) -> Path:
    value = _env(name)
    path = Path(value).expanduser() if value else default
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _parse_routes(raw: str | None) -> dict[str, list[str]]:
    """Parse "Finance=a@x.com;b@x.com,HR=hr@x.com" into {dept: [emails]}."""
    routes: dict[str, list[str]] = {}
    if not raw:
        return routes
    for entry in raw.split(","):
        if "=" not in entry:
            continue
        dept, emails = entry.split("=", 1)
        addresses = [e.strip() for e in emails.split(";") if e.strip()]
        if dept.strip() and addresses:
            routes[dept.strip().lower()] = addresses
    return routes


@dataclass
class Settings:
    # --- Models ---
    classifier_model: str = field(
        default_factory=lambda: _env("CLASSIFIER_MODEL", str(PROJECT_ROOT / "models" / "department_classifier"))
    )
    # Weights dtype for an IndicBERT-v3 classifier: auto = bfloat16 on GPU, float32 on CPU.
    classifier_dtype: str = field(default_factory=lambda: _env("CLASSIFIER_DTYPE", "auto"))
    departments: list[str] = field(
        default_factory=lambda: [d.strip() for d in _env("DEPARTMENTS", ",".join(DEFAULT_DEPARTMENTS)).split(",")]
    )
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    )
    spacy_model: str = field(default_factory=lambda: _env("SPACY_MODEL", "en_core_web_md"))

    # --- Chunking (must fit the embedding model's max sequence length) ---
    chunk_tokens: int = field(default_factory=lambda: _env_int("CHUNK_TOKENS", 120))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 20))

    # --- OCR ---
    ocr_langs: str = field(default_factory=lambda: _env("OCR_LANGS", "eng+mal"))
    ocr_dpi: int = field(default_factory=lambda: _env_int("OCR_DPI", 300))
    # Pages with less native text than this are OCR'd as scanned pages.
    ocr_min_text_chars: int = field(default_factory=lambda: _env_int("OCR_MIN_TEXT_CHARS", 50))
    tesseract_cmd: str | None = field(default_factory=lambda: _env("TESSERACT_CMD"))

    # --- Pinecone ---
    pinecone_api_key: str | None = field(default_factory=lambda: _env("PINECONE_API_KEY"))
    pinecone_index: str = field(default_factory=lambda: _env("PINECONE_INDEX", "doc-embeddings"))
    pinecone_namespace: str = field(default_factory=lambda: _env("PINECONE_NAMESPACE", "default"))
    pinecone_cloud: str = field(default_factory=lambda: _env("PINECONE_CLOUD", "aws"))
    pinecone_region: str = field(default_factory=lambda: _env("PINECONE_REGION", "us-east-1"))

    # --- Gemini ---
    gemini_api_key: str | None = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_max_output_tokens: int = field(default_factory=lambda: _env_int("GEMINI_MAX_OUTPUT_TOKENS", 8192))
    # Documents longer than this (characters) are summarised in two passes.
    summary_single_pass_chars: int = field(default_factory=lambda: _env_int("SUMMARY_SINGLE_PASS_CHARS", 300_000))
    qna_top_k: int = field(default_factory=lambda: _env_int("QNA_TOP_K", 8))

    # --- Email ingestion (IMAP) and routing (SMTP) ---
    email_user: str | None = field(default_factory=lambda: _env("EMAIL_USER"))
    email_password: str | None = field(default_factory=lambda: _env("EMAIL_APP_PASSWORD"))
    imap_server: str = field(default_factory=lambda: _env("IMAP_SERVER", "imap.gmail.com"))
    imap_mailbox: str = field(default_factory=lambda: _env("IMAP_MAILBOX", "INBOX"))
    email_poll_seconds: int = field(default_factory=lambda: _env_int("EMAIL_POLL_SECONDS", 60))
    max_attachment_mb: int = field(default_factory=lambda: _env_int("MAX_ATTACHMENT_MB", 50))
    smtp_server: str = field(default_factory=lambda: _env("SMTP_SERVER", "smtp.gmail.com"))
    smtp_port: int = field(default_factory=lambda: _env_int("SMTP_PORT", 465))
    department_routes: dict[str, list[str]] = field(default_factory=lambda: _parse_routes(_env("DEPARTMENT_ROUTES")))

    # --- Storage ---
    data_dir: Path = field(default_factory=lambda: _env_path("DATA_DIR", PROJECT_ROOT / "data"))

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "output"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "docload.db"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.inbox_dir, self.uploads_dir, self.output_dir):
            d.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def override_settings(**kwargs) -> Settings:
    """Replace the active settings (used by tests)."""
    global _settings
    _settings = Settings(**kwargs) if kwargs else Settings()
    return _settings
