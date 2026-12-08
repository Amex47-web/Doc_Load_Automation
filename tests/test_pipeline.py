import pymupdf

from docload import storage
from docload.pipeline import PipelineOptions, file_hash, process_pdf

LIGHT = PipelineOptions(classify=False, index=False, summarise=False, highlight=True)


def test_process_pdf_extracts_stores_and_highlights(sample_pdf):
    doc = process_pdf(sample_pdf, options=LIGHT)

    assert doc["status"] == "done"
    assert doc["doc_id"] == file_hash(sample_pdf)
    assert doc["page_count"] == 1
    assert doc["language"] == "en"
    kinds = {f["kind"] for f in doc["findings"]}
    assert kinds == {"deadline", "financial"}

    with pymupdf.open(doc["highlighted_path"]) as out:
        assert len(list(out[0].annots())) >= 2

    assert storage.get_document(doc["doc_id"])["status"] == "done"


def test_same_file_is_not_processed_twice(sample_pdf):
    process_pdf(sample_pdf, options=LIGHT)
    again = process_pdf(sample_pdf, options=LIGHT)
    assert again.get("skipped") is True
    forced = process_pdf(sample_pdf, options=LIGHT, force=True)
    assert not forced.get("skipped")


def test_missing_services_become_warnings(sample_pdf):
    doc = process_pdf(sample_pdf, options=PipelineOptions(classify=False, index=False, summarise=True))
    assert any("GEMINI_API_KEY" in w for w in doc["warnings"])
    assert doc["department"] == "Unknown"


def test_upcoming_deadlines(sample_pdf):
    process_pdf(sample_pdf, options=LIGHT)
    found = storage.upcoming_deadlines(days=3650)
    assert found and found[0]["date_iso"] == "2027-02-20"
