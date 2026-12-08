"""Send each processed document to its department by email (SMTP)."""
from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from . import storage
from .config import get_settings
from .retry import with_retry

log = logging.getLogger(__name__)
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # Gmail's limit is 25 MB including encoding overhead


def recipients_for(department: str | None) -> list[str]:
    if not department:
        return []
    return get_settings().department_routes.get(department.lower(), [])


def build_message(doc: dict[str, Any], to: list[str], sender: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = f"[DocLoad] {doc.get('department') or 'Unknown'}: {doc['filename']}"
    msg["From"] = sender
    msg["To"] = ", ".join(to)

    lines = [
        f"Document: {doc['filename']}",
        f"Department: {doc.get('department')} (confidence {doc.get('confidence')})",
    ]
    if doc.get("sender"):
        lines.append(f"Received from: {doc['sender']} — {doc.get('subject') or ''}")
    lines += ["", doc.get("summary_md") or "(No summary available)", ""]

    deadlines = [f for f in doc.get("findings", []) if f["kind"] == "deadline"]
    if deadlines:
        lines.append("Deadlines found:")
        for f in deadlines[:20]:
            when = f" [{f['date_iso']}]" if f.get("date_iso") else ""
            lines.append(f"- p.{f['page']}: {f['value']}{when} — {f['context'][:200]}")
    msg.set_content("\n".join(lines))

    attachment = doc.get("highlighted_path") or doc.get("stored_path")
    if attachment and Path(attachment).is_file() and Path(attachment).stat().st_size <= MAX_ATTACHMENT_BYTES:
        msg.add_attachment(Path(attachment).read_bytes(), maintype="application", subtype="pdf",
                           filename=Path(attachment).name)
    return msg


def route_document(doc: dict[str, Any]) -> list[str]:
    """Email the document summary to its department. Returns the addresses used."""
    settings = get_settings()
    to = recipients_for(doc.get("department"))
    if not to:
        log.info("No route configured for department %r (set DEPARTMENT_ROUTES)", doc.get("department"))
        return []
    if not (settings.email_user and settings.email_password):
        log.warning("EMAIL_USER / EMAIL_APP_PASSWORD not set; cannot send routing email")
        return []

    msg = build_message(doc, to, settings.email_user)

    def send():
        with smtplib.SMTP_SSL(settings.smtp_server, settings.smtp_port, timeout=60) as smtp:
            smtp.login(settings.email_user, settings.email_password)
            smtp.send_message(msg)

    with_retry(send, "SMTP send", attempts=3)
    storage.set_routed(doc["doc_id"], to)
    log.info("Routed %s to %s", doc["filename"], ", ".join(to))
    return to
