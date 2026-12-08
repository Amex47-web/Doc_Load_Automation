# Doc Load Automation

Automatically reads incoming documents (English and Malayalam, including scanned PDFs), works out
which department they belong to, pulls out deadlines and amounts, writes an action-focused summary,
highlights the important parts of the PDF, and emails the result to the right department. Built for
metro-rail document overload (KMRL), but nothing is specific to one organization.

```
Email inbox ─┐
Upload (API) ├─► extract text ─► find deadlines & amounts ─► classify department ─► index (Pinecone)
CLI ─────────┘   (OCR when needed)   (English + Malayalam)      (fine-tuned model)      │
                                                                                        ▼
        Dashboard / API ◄── SQLite results ◄── highlight PDF ◄── summary (Gemini) ◄─────┘
                                   └──► email to department (SMTP)
```

## Setup

1. **Python 3.11** and **Tesseract OCR** with Malayalam data:
   - macOS: `brew install tesseract tesseract-lang`
   - Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-mal`
   - Windows: install from the UB Mannheim build (tick Malayalam), then set `TESSERACT_CMD` in `.env`.
2. Install:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate            # Windows: .venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```
3. Configure: `cp .env.example .env`, then fill in at least `GEMINI_API_KEY` and `PINECONE_API_KEY`.
4. Put the fine-tuned department classifier in `models/department_classifier/` (or set
   `CLASSIFIER_MODEL`). Without it, everything else still works and the department is `Unknown`.

## Usage

```bash
python -m docload process pdfs/finance.pdf        # process one or more PDFs
python -m docload process a.pdf --route           # ...and email the result to the department
python -m docload ask "What is the bid deadline?" --doc <doc_id>
python -m docload list                            # processed documents
python -m docload deadlines --days 30             # upcoming deadlines across documents
python -m docload watch-email                     # process PDF attachments as they arrive
python -m docload serve                           # API + dashboard on http://127.0.0.1:8000
```

Useful flags for `process`: `--force` (redo a file already processed), `--json`, and
`--no-summary / --no-index / --no-classify / --no-highlight` to skip stages.

API docs are at `http://127.0.0.1:8000/docs` while the server runs. Main endpoints:
`POST /documents` (upload), `GET /documents`, `GET /documents/{id}`, `GET /documents/{id}/highlighted`,
`POST /documents/{id}/ask`, `POST /ask` (all documents), `GET /deadlines`, `POST /documents/{id}/route`.

Docker: `docker build -t docload . && docker run -p 8000:8000 --env-file .env -v $PWD/data:/app/data -v $PWD/models:/app/models docload`

## How it works

| Stage | Module | Notes |
|---|---|---|
| Text extraction | `extract.py` | Uses the PDF text layer. OCRs (eng+mal, 300 dpi) pages that are scanned **or** whose Malayalam text layer is corrupt (broken font maps are common in government PDFs). |
| Deadlines & amounts | `ner.py` | English: spaCy + regex, a date counts as a deadline only near a deadline phrase in the same sentence. Malayalam: month names, `അവസാന തീയതി`, `വരെ`, `രൂപ/ലക്ഷം/കോടി` patterns. Dates are normalised to ISO for the deadline view. |
| Chunking | `text_utils.py` | 120-token chunks using the embedding model's own tokenizer, so nothing is cut off when embedded. |
| Department | `classify.py` | Fine-tuned transformer; class probabilities averaged over all chunks. |
| Search index | `vector_store.py` | Multilingual MiniLM embeddings in Pinecone. Vector IDs are `content-hash#page#chunk`, so re-processing replaces old vectors and same-named files never collide. |
| Summary & Q&A | `llm.py` | Gemini reads the whole document (two-pass for very long ones) and returns structured JSON with page citations. Q&A retrieves by the question and answers in the question's language. |
| Highlighting | `highlight.py` | Amber = deadline, green = amount; hover shows the normalised date. Works on scanned pages via OCR word boxes. |
| Storage | `storage.py` | SQLite at `data/docload.db`; files in `data/inbox`, `data/uploads`, `data/output`. |
| Email | `email_ingest.py`, `routing.py` | Unread mail is processed then marked read; filenames are sanitised; reconnects automatically. |

## Tests

```bash
pytest
```

The tests run offline (no API keys or model downloads needed).

## Project layout

```
docload/      application package
tests/        pytest suite
pdfs/         sample documents
notebooks/    research notebooks (classifier experiments)
archive/      old scripts and indexes kept for reference (ignored by git)
```
