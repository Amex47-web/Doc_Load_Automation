import pymupdf
import pytest

from docload import classify, config


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path):
    """Every test gets its own data dir and no external services."""
    settings = config.override_settings(
        data_dir=tmp_path / "data",
        gemini_api_key=None,
        pinecone_api_key=None,
        email_user=None,
        email_password=None,
        classifier_model=str(tmp_path / "no-model"),
        department_routes={"finance": ["finance@example.com"]},
    )
    classify.is_available.cache_clear()
    yield settings
    config.override_settings()


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "tender.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Tender notice for station maintenance.\n"
        "The last date for submission of bids is 20-02-2027 15:00:00.\n"
        "An EMD of Rs. 50,000 must be paid with the bid.\n"
        "This document was prepared by the Operations team.",
        fontsize=11,
    )
    doc.save(path)
    doc.close()
    return path
