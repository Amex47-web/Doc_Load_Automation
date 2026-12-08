from email.message import EmailMessage

from docload.email_ingest import pdf_attachments, safe_filename
from docload.routing import build_message, recipients_for


def test_safe_filename_blocks_path_traversal():
    name = safe_filename("../../etc/passwd.pdf", b"%PDF-1.4")
    assert "/" not in name and ".." not in name and name.endswith(".pdf")


def test_safe_filename_handles_encoded_and_empty_names():
    assert safe_filename("=?utf-8?q?Tender_=E2=82=B9.pdf?=", b"%PDF").endswith(".pdf")
    assert "attachment" in safe_filename(None, b"%PDF")


def test_only_real_pdfs_are_accepted():
    msg = EmailMessage()
    msg.set_content("hi")
    msg.add_attachment(b"%PDF-1.4 real", maintype="application", subtype="pdf", filename="a.pdf")
    msg.add_attachment(b"MZ fake", maintype="application", subtype="pdf", filename="virus.pdf")
    msg.add_attachment(b"col1,col2", maintype="text", subtype="csv", filename="data.csv")
    found = pdf_attachments(msg)
    assert [name for name, _ in found] == ["a.pdf"]


def test_routing_lookup_is_case_insensitive():
    assert recipients_for("Finance") == ["finance@example.com"]
    assert recipients_for("HR") == []


def test_routing_message_contains_summary_and_deadlines():
    doc = {
        "doc_id": "abc", "filename": "t.pdf", "department": "Finance", "confidence": 0.9,
        "summary_md": "**Overview**\nPay the EMD.",
        "findings": [{"kind": "deadline", "page": 1, "value": "20-02-2027", "date_iso": "2027-02-20",
                      "context": "Last date 20-02-2027"}],
    }
    msg = build_message(doc, ["finance@example.com"], "bot@example.com")
    body = msg.get_content()
    assert "Pay the EMD" in body and "2027-02-20" in body
    assert msg["Subject"] == "[DocLoad] Finance: t.pdf"
