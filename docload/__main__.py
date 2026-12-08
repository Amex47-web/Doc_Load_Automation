"""Command line interface.

    python -m docload process FILE.pdf [--force] [--route] [--json] [--no-summary] ...
    python -m docload ask "question" [--doc DOC_ID]
    python -m docload list [--department Finance]
    python -m docload deadlines [--days 30]
    python -m docload watch-email [--once] [--no-route]
    python -m docload serve [--host 127.0.0.1] [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

# Quieter model loading (must be set before transformers is imported).
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "urllib3", "sentence_transformers", "huggingface_hub", "pinecone", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.ERROR)


def _print_document(doc: dict) -> None:
    print(f"\n=== {doc['filename']}  (id {doc['doc_id']}) ===")
    conf = doc.get("confidence")
    print(f"Department : {doc.get('department')}" + (f"  ({conf:.0%})" if conf is not None else ""))
    print(f"Language   : {doc.get('language')}   Pages: {doc.get('page_count')}")
    if doc.get("highlighted_path"):
        print(f"Highlighted: {doc['highlighted_path']}")
    print("\n--- Summary ---")
    print(doc.get("summary_md") or "(none)")
    for kind, title in (("deadline", "Deadlines"), ("financial", "Amounts")):
        items = [f for f in doc.get("findings", []) if f["kind"] == kind]
        print(f"\n--- {title} ({len(items)}) ---")
        for f in items:
            when = f" [{f['date_iso']}]" if f.get("date_iso") else ""
            print(f"p.{f['page']}: {f['value']}{when}\n    {f['context'][:240]}")
    for w in doc.get("warnings") or []:
        print(f"\nWARNING: {w}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docload", description="Document load automation pipeline")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("process", help="Process one or more PDFs")
    p.add_argument("files", nargs="+")
    p.add_argument("--force", action="store_true", help="Reprocess even if already done")
    p.add_argument("--route", action="store_true", help="Email the result to the department")
    p.add_argument("--json", action="store_true", help="Print JSON instead of text")
    p.add_argument("--no-classify", action="store_true")
    p.add_argument("--no-index", action="store_true")
    p.add_argument("--no-summary", action="store_true")
    p.add_argument("--no-highlight", action="store_true")

    a = sub.add_parser("ask", help="Ask a question about indexed documents")
    a.add_argument("question")
    a.add_argument("--doc", help="Restrict to one document id")
    a.add_argument("--top-k", type=int)

    ls = sub.add_parser("list", help="List processed documents")
    ls.add_argument("--department")
    ls.add_argument("--status")

    d = sub.add_parser("deadlines", help="Upcoming deadlines")
    d.add_argument("--days", type=int, default=30)
    d.add_argument("--department")

    w = sub.add_parser("watch-email", help="Process PDF attachments from the mailbox")
    w.add_argument("--once", action="store_true", help="Check once and exit")
    w.add_argument("--no-route", action="store_true", help="Do not email results to departments")

    s = sub.add_parser("serve", help="Run the API and dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    if args.command == "process":
        from .pipeline import PipelineOptions, process_pdf
        from .routing import route_document

        options = PipelineOptions(classify=not args.no_classify, index=not args.no_index,
                                  summarise=not args.no_summary, highlight=not args.no_highlight)
        failures = 0
        for path in args.files:
            try:
                doc = process_pdf(path, source="cli", options=options, force=args.force)
            except Exception as exc:
                print(f"FAILED {path}: {exc}", file=sys.stderr)
                failures += 1
                continue
            if args.route and not doc.get("skipped"):
                route_document(doc)
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2, default=str))
            else:
                _print_document(doc)
        return 1 if failures else 0

    if args.command == "ask":
        from .pipeline import ask_question

        result = ask_question(args.question, doc_id=args.doc, top_k=args.top_k)
        print(result["answer"])
        print("\nSources:")
        for src in result["sources"]:
            print(f"  {src['filename']} p.{src['page']} (score {src['score']})")
        return 0

    if args.command == "list":
        from .storage import list_documents

        for doc in list_documents(department=args.department, status=args.status):
            print(f"{doc['doc_id']}  {doc['status']:<10} {str(doc['department']):<12} {doc['filename']}")
        return 0

    if args.command == "deadlines":
        from .storage import upcoming_deadlines

        for f in upcoming_deadlines(days=args.days, department=args.department):
            print(f"{f['date_iso']}  {str(f['department']):<12} {f['filename']} p.{f['page']}: {f['context'][:120]}")
        return 0

    if args.command == "watch-email":
        from .email_ingest import watch

        watch(route=not args.no_route, once=args.once)
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("docload.api:app", host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
