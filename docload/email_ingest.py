"""Watch an IMAP mailbox, process new PDF attachments and route them."""
from __future__ import annotations

import email
import hashlib
import imaplib
import logging
import re
import time
from datetime import datetime
from email.header import decode_header, make_header
from email.message import Message
from email.utils import parseaddr
from pathlib import Path

from .config import get_settings

log = logging.getLogger(__name__)


def safe_filename(name: str | None, payload: bytes) -> str:
    """A filesystem-safe, unique name. Blocks path traversal like '../../x.pdf'."""
    try:
        decoded = str(make_header(decode_header(name or "")))
    except Exception:
        decoded = name or ""
    base = Path(decoded.replace("\\", "/")).name  # drop any directory parts
    stem = re.sub(r"[^\w\-. ]+", "_", Path(base).stem).strip(" ._")[:80] or "attachment"
    digest = hashlib.sha256(payload).hexdigest()[:8]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{digest}_{stem}.pdf"


def pdf_attachments(msg: Message) -> list[tuple[str | None, bytes]]:
    max_bytes = get_settings().max_attachment_mb * 1024 * 1024
    found = []
    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        filename = part.get_filename()
        is_pdf = part.get_content_type() == "application/pdf" or (filename or "").lower().endswith(".pdf")
        if not is_pdf:
            continue
        payload = part.get_payload(decode=True) or b""
        if not payload.startswith(b"%PDF"):
            log.warning("Skipping %r: not a real PDF", filename)
            continue
        if len(payload) > max_bytes:
            log.warning("Skipping %r: larger than %d MB", filename, get_settings().max_attachment_mb)
            continue
        found.append((filename, payload))
    return found


def _decode(value: str | None) -> str:
    try:
        return str(make_header(decode_header(value or "")))
    except Exception:
        return value or ""


def check_mailbox(mail: imaplib.IMAP4_SSL, route: bool = True) -> int:
    """Process all unread emails once. Returns the number of PDFs processed."""
    from . import pipeline, routing

    settings = get_settings()
    settings.ensure_dirs()
    mail.select(settings.imap_mailbox)
    status, data = mail.search(None, "UNSEEN")
    if status != "OK":
        raise imaplib.IMAP4.error(f"search failed: {status}")
    ids = data[0].split()
    if not ids:
        return 0
    log.info("Found %d unread emails", len(ids))

    processed = 0
    for eid in ids:
        # PEEK so the email stays unread until it has been handled.
        status, msg_data = mail.fetch(eid, "(BODY.PEEK[])")
        if status != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
            log.warning("Could not fetch email %s", eid)
            continue
        msg = email.message_from_bytes(msg_data[0][1])
        sender = parseaddr(msg.get("From", ""))[1]
        subject = _decode(msg.get("Subject"))

        for name, payload in pdf_attachments(msg):
            path = settings.inbox_dir / safe_filename(name, payload)
            path.write_bytes(payload)
            log.info("Saved attachment from %s: %s", sender, path.name)
            try:
                doc = pipeline.process_pdf(path, source="email", sender=sender, subject=subject)
                processed += 1
                if route and not doc.get("skipped"):
                    routing.route_document(doc)
            except Exception:
                log.exception("Failed to process %s", path.name)

        mail.store(eid, "+FLAGS", "\\Seen")
    return processed


def _login() -> imaplib.IMAP4_SSL:
    settings = get_settings()
    if not (settings.email_user and settings.email_password):
        raise RuntimeError("Set EMAIL_USER and EMAIL_APP_PASSWORD in .env to use the email watcher")
    mail = imaplib.IMAP4_SSL(settings.imap_server)
    mail.login(settings.email_user, settings.email_password)
    log.info("Logged in to %s as %s", settings.imap_server, settings.email_user)
    return mail


def watch(route: bool = True, once: bool = False) -> None:
    """Poll the mailbox forever, reconnecting after network errors."""
    settings = get_settings()
    backoff = 5
    mail = None
    while True:
        try:
            if mail is None:
                mail = _login()
            check_mailbox(mail, route=route)
            backoff = 5
            if once:
                break
            time.sleep(settings.email_poll_seconds)
        except KeyboardInterrupt:
            log.info("Stopping email watcher")
            break
        except (imaplib.IMAP4.abort, imaplib.IMAP4.error, OSError) as exc:
            login_failed = mail is None and isinstance(exc, imaplib.IMAP4.error) and not isinstance(
                exc, imaplib.IMAP4.abort)
            if once or login_failed:  # wrong credentials will not fix themselves
                raise
            log.warning("Mailbox connection problem (%s); reconnecting in %ds", exc, backoff)
            mail = None
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)
    if mail is not None:
        try:
            mail.logout()
        except Exception:
            pass
