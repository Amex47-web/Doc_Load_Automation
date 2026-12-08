from fastapi.testclient import TestClient

from docload import api, pipeline


def test_upload_list_and_fetch(sample_pdf, monkeypatch):
    light = pipeline.PipelineOptions(classify=False, index=False, summarise=False)
    monkeypatch.setattr(api, "process_pdf", lambda path, **kw: pipeline.process_pdf(path, options=light, **kw))
    client = TestClient(api.app)

    r = client.post("/documents", files={"file": ("tender.pdf", sample_pdf.read_bytes(), "application/pdf")})
    assert r.status_code == 202
    doc_id = r.json()["doc_id"]

    doc = client.get(f"/documents/{doc_id}").json()  # background task has run by now
    assert doc["status"] == "done" and doc["findings"]
    assert client.get(f"/documents/{doc_id}/highlighted").status_code == 200
    assert any(d["doc_id"] == doc_id for d in client.get("/documents").json())
    assert client.get("/deadlines?days=3650").json()

    again = client.post("/documents", files={"file": ("tender.pdf", sample_pdf.read_bytes(), "application/pdf")})
    assert again.json()["already_exists"] is True


def test_rejects_non_pdf():
    client = TestClient(api.app)
    r = client.post("/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400


def test_ask_requires_services():
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": "What is due?"}).status_code == 503


def test_dashboard_served():
    assert "Doc Load Automation" in TestClient(api.app).get("/").text
