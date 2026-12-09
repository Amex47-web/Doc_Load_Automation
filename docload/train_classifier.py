"""Fine-tune IndicBERT-v3 as the department classifier.

Training data, either:

* ``--pdf-dir DIR`` with one sub-folder per department (``DIR/Finance/*.pdf``,
  ``DIR/HR/*.pdf`` ...). PDFs are read and chunked exactly as the pipeline does
  at run time (same OCR, same 120-token chunks), so the model trains on the
  kind of text it will see. Use ``--save-csv`` to keep the chunks and skip OCR
  on the next run.
* ``--csv FILE`` with ``text`` and ``department`` columns, plus ``source_file``
  so chunks of one document stay on the same side of the train/validation
  split (the format written by notebooks/SIH.ipynb and by ``--save-csv``).

Example (GPU with >= 24 GB, e.g. L4 / A10 / A100):

    python -m docload.train_classifier --pdf-dir data/training --save-csv data/training_chunks.csv
    python -m docload.train_classifier --csv data/training_chunks.csv --epochs 4

Smaller GPUs (12-16 GB): add ``--load-in-4bit`` (QLoRA, needs bitsandbytes).

The result is written to ``models/department_classifier`` (``--output``), which
is where the pipeline looks for the classifier by default.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("docload.train_classifier")

DEFAULT_BASE_MODEL = "ai4bharat/IndicBERT-v3-4B"
MIN_CHUNK_CHARS = 20


@dataclass
class Example:
    text: str
    label: str
    group: str  # source document; never split across train / validation


# ------------------------------------------------------------------- data


def load_csv(path: Path) -> list[Example]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        label_col = "department" if "department" in fields else "label" if "label" in fields else None
        if "text" not in fields or label_col is None:
            raise SystemExit(f"{path} needs a 'text' column and a 'department' (or 'label') column; has {sorted(fields)}")
        if "source_file" not in fields:
            log.warning("No 'source_file' column: each row is treated as its own document, so overlapping "
                        "chunks of one document can land in both train and validation (inflated scores).")
        examples = []
        for i, row in enumerate(reader):
            text, label = (row.get("text") or "").strip(), (row.get(label_col) or "").strip()
            if len(text) >= MIN_CHUNK_CHARS and label:
                examples.append(Example(text, label, row.get("source_file") or f"row-{i}"))
    return examples


def load_pdf_dir(root: Path) -> list[Example]:
    """Read DIR/<Department>/*.pdf with the pipeline's own extraction and chunking."""
    from . import vector_store
    from .config import get_settings
    from .extract import extract_pdf
    from .text_utils import chunk_by_tokens

    # Same chunking as pipeline.process_pdf, so training text matches run-time text.
    tokenizer = vector_store.get_chunk_tokenizer()
    limit = vector_store.chunk_token_limit()
    overlap = min(get_settings().chunk_overlap, limit // 4)

    examples: list[Example] = []
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if not folders:
        raise SystemExit(f"{root} has no department sub-folders (expected e.g. {root}/Finance/*.pdf)")
    for folder in folders:
        pdfs = sorted(folder.rglob("*.pdf"))
        log.info("%s: %d PDFs", folder.name, len(pdfs))
        for pdf in pdfs:
            try:
                pages = extract_pdf(str(pdf))
            except Exception as exc:
                log.warning("Skipping %s: %s", pdf, exc)
                continue
            group = str(pdf.relative_to(root))
            for page in pages:
                if page.text:
                    for chunk in chunk_by_tokens(page.text, tokenizer, limit, overlap):
                        if len(chunk) >= MIN_CHUNK_CHARS:
                            examples.append(Example(chunk, folder.name, group))
    return examples


def save_csv(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_file", "department", "text"])
        for ex in examples:
            writer.writerow([ex.group, ex.label, ex.text])
    log.info("Saved %d chunks to %s", len(examples), path)


def grouped_split(examples: list[Example], val_fraction: float, test_fraction: float, seed: int):
    """Split by document, stratified by department, so no document is in two splits."""
    by_label: dict[str, list[str]] = defaultdict(list)
    doc_label: dict[str, str] = {}
    for group, labels in _group_labels(examples).items():
        label = labels.most_common(1)[0][0]
        doc_label[group] = label
        by_label[label].append(group)

    rng = random.Random(seed)
    split_of: dict[str, str] = {}
    for label, docs in sorted(by_label.items()):
        docs = sorted(docs)
        rng.shuffle(docs)
        n = len(docs)
        n_test = int(round(n * test_fraction)) if n >= 5 else 0
        n_val = max(1, int(round(n * val_fraction))) if n >= 3 else 0
        if n_val == 0:
            log.warning("Department %r has only %d document(s); all used for training, none for validation.", label, n)
        for i, doc in enumerate(docs):
            split_of[doc] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    splits: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    for ex in examples:
        splits[split_of[ex.group]].append(ex)
    return splits["train"], splits["val"], splits["test"]


def _group_labels(examples: list[Example]) -> dict[str, Counter]:
    groups: dict[str, Counter] = defaultdict(Counter)
    for ex in examples:
        groups[ex.group][ex.label] += 1
    return groups


# ---------------------------------------------------------------- metrics


def classification_metrics(y_true: list[int], y_pred: list[int], labels: list[str]) -> dict:
    k = len(labels)
    confusion = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1
    per_class, f1s = {}, []
    for i, name in enumerate(labels):
        tp = confusion[i][i]
        fp = sum(confusion[r][i] for r in range(k)) - tp
        fn = sum(confusion[i]) - tp
        support = sum(confusion[i])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
                           "support": support}
        if support:
            f1s.append(f1)
    total = len(y_true)
    return {
        "accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class,
        "confusion": {"labels": labels, "matrix": confusion},
        "count": total,
    }


# ---------------------------------------------------------------- training


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _encode(tokenizer, examples: list[Example], label_ids: dict[str, int], max_length: int, device):
    import torch

    enc = tokenizer([ex.text for ex in examples], padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt")
    labels = torch.tensor([label_ids[ex.label] for ex in examples], dtype=torch.long)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device), labels.to(device)


def evaluate(model, tokenizer, examples, label_ids, labels, max_length, batch_size, device, autocast):
    """Chunk-level metrics, plus document-level metrics using the pipeline's rule
    (average the chunk probabilities of a document, take the largest)."""
    import torch

    if not examples:
        return None
    model.eval()
    chunk_true, chunk_pred = [], []
    doc_probs: dict[str, torch.Tensor] = {}
    doc_counts: Counter = Counter()
    doc_true: dict[str, int] = {}
    with torch.no_grad():
        for batch in _batches(examples, batch_size):
            ids, mask, y = _encode(tokenizer, batch, label_ids, max_length, device)
            with autocast():
                logits = model(input_ids=ids, attention_mask=mask).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            chunk_true += y.tolist()
            chunk_pred += probs.argmax(dim=-1).tolist()
            for ex, p in zip(batch, probs):
                doc_probs[ex.group] = doc_probs.get(ex.group, torch.zeros_like(p)) + p
                doc_counts[ex.group] += 1
    for group, counter in _group_labels(examples).items():
        doc_true[group] = label_ids[counter.most_common(1)[0][0]]
    groups = sorted(doc_probs)
    doc_pred = [int((doc_probs[g] / doc_counts[g]).argmax()) for g in groups]
    model.train()
    return {
        "chunk": classification_metrics(chunk_true, chunk_pred, labels),
        "document": classification_metrics([doc_true[g] for g in groups], doc_pred, labels),
    }


def train(args) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    from .indicbert import (LORA_TARGETS, ClassifierMeta, IndicBertClassifier, choose_backbone_call,
                            default_dtype, load_base_model, resolved_revision, save_classifier)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- data
    if args.csv:
        examples = load_csv(Path(args.csv))
    else:
        examples = load_pdf_dir(Path(args.pdf_dir))
        if args.save_csv:
            save_csv(examples, Path(args.save_csv))
    if not examples:
        raise SystemExit("No training examples found.")
    labels = sorted({ex.label for ex in examples})
    if len(labels) < 2:
        raise SystemExit(f"Need at least two departments, found {labels}")
    label_ids = {name: i for i, name in enumerate(labels)}
    train_set, val_set, test_set = grouped_split(examples, args.val_fraction, args.test_fraction, args.seed)
    log.info("Departments: %s", labels)
    for name, part in (("train", train_set), ("val", val_set), ("test", test_set)):
        log.info("%-5s %5d chunks from %3d documents  %s", name, len(part), len({e.group for e in part}),
                 dict(sorted(Counter(e.label for e in part).items())))

    # ---- model
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if device == "cpu":
        log.warning("Training on CPU. Fine for a smoke test; a 4B model needs a GPU for real training.")
    dtype = default_dtype(device, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = load_base_model(args.base_model, args.revision, dtype, load_in_4bit=args.load_in_4bit,
                         device=None if args.load_in_4bit else device)
    call, bidirectional, hidden_size = choose_backbone_call(lm, tokenizer, device)
    log.info("Backbone call: %s, bidirectional attention: %s, hidden size: %d", call, bidirectional, hidden_size)
    if not bidirectional and not args.allow_causal:
        raise SystemExit(
            "The base model's attention is causal, not bidirectional, so this is not loading as IndicBERT-v3 "
            "should (often a transformers version that the model's remote code does not support). "
            "Fix that first, or pass --allow-causal to train anyway."
        )

    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        lm = prepare_model_for_kbit_training(lm, use_gradient_checkpointing=args.gradient_checkpointing)
    elif args.gradient_checkpointing and hasattr(lm, "gradient_checkpointing_enable"):
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora = dict(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                target_modules=args.lora_targets or LORA_TARGETS, bias="none")
    lm = get_peft_model(lm, LoraConfig(**lora))
    model = IndicBertClassifier(lm, call, hidden_size, len(labels), dropout=args.head_dropout)
    model.head.to(device)
    lm.print_trainable_parameters()

    # ---- optimisation
    counts = Counter(label_ids[e.label] for e in train_set)
    class_weights = None
    if args.class_weights == "balanced":
        n = len(train_set)
        class_weights = torch.tensor([n / (len(labels) * counts[i]) if counts[i] else 0.0 for i in range(len(labels))],
                                     dtype=torch.float32, device=device)
        log.info("Class weights: %s", {labels[i]: round(float(w), 3) for i, w in enumerate(class_weights)})

    lora_params = [p for p in lm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.0},
        {"params": model.head.parameters(), "lr": args.head_lr, "weight_decay": 0.01},
    ])
    steps_per_epoch = math.ceil(len(train_set) / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)

    use_bf16 = device == "cuda" and dtype == torch.bfloat16

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else _nullcontext()

    output = Path(args.output)
    trainable = lambda: {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    best_score, best_state, best_metrics, bad_epochs = -1.0, None, None, 0
    history = []

    model.train()
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = train_set[:]
        random.Random(args.seed + epoch).shuffle(order)
        started, running = time.time(), 0.0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(_batches(order, args.batch_size), start=1):
            ids, mask, y = _encode(tokenizer, batch, label_ids, args.max_length, device)
            with autocast():
                loss = model(input_ids=ids, attention_mask=mask, labels=y, class_weights=class_weights).loss
            (loss / args.grad_accum).backward()
            running += float(loss.detach())
            if i % args.grad_accum == 0 or i * args.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    log.info("epoch %d step %d/%d loss %.4f", epoch, step, total_steps, running / i)

        train_loss = running / max(1, math.ceil(len(order) / args.batch_size))
        val = evaluate(model, tokenizer, val_set, label_ids, labels, args.max_length, args.eval_batch_size,
                       device, autocast)
        record = {"epoch": epoch, "train_loss": round(train_loss, 4), "seconds": round(time.time() - started)}
        if val:
            record.update(val_chunk_macro_f1=val["chunk"]["macro_f1"], val_chunk_accuracy=val["chunk"]["accuracy"],
                          val_doc_macro_f1=val["document"]["macro_f1"], val_doc_accuracy=val["document"]["accuracy"])
        history.append(record)
        log.info("epoch %d: %s", epoch, record)

        score = val["chunk"]["macro_f1"] if val else -train_loss  # no validation set: keep the last epoch
        if score > best_score:
            best_score, best_state, best_metrics, bad_epochs = score, trainable(), val, 0
        else:
            bad_epochs += 1
            if val and bad_epochs >= args.patience:
                log.info("No improvement for %d epochs; stopping early.", bad_epochs)
                break

    # ---- restore the best epoch, test, save
    if best_state is not None:
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in best_state.items():
                params[name].copy_(value.to(params[name].device))
    test = evaluate(model, tokenizer, test_set, label_ids, labels, args.max_length, args.eval_batch_size,
                    device, autocast)

    metrics = {"history": history, "validation": best_metrics, "test": test,
               "data": {"train_chunks": len(train_set), "val_chunks": len(val_set), "test_chunks": len(test_set)}}
    meta = ClassifierMeta(
        base_model=args.base_model, revision=resolved_revision(lm.get_base_model(), args.revision),
        labels=labels, max_length=args.max_length, hidden_size=hidden_size, backbone_call=call,
        bidirectional=bidirectional, lora={k: v for k, v in lora.items()},
        metrics={k: v for k, v in (("validation", _summary(best_metrics)), ("test", _summary(test))) if v},
    )
    save_classifier(model, tokenizer, meta, output)
    (output / "training_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Saved classifier to %s", output)
    for name, result in (("validation", best_metrics), ("test", test)):
        if result:
            log.info("%s: chunk macro-F1 %.3f (acc %.3f) | document macro-F1 %.3f (acc %.3f)", name,
                     result["chunk"]["macro_f1"], result["chunk"]["accuracy"],
                     result["document"]["macro_f1"], result["document"]["accuracy"])
    return metrics


def _summary(result: dict | None) -> dict | None:
    if not result:
        return None
    return {level: {"accuracy": result[level]["accuracy"], "macro_f1": result[level]["macro_f1"],
                    "count": result[level]["count"]} for level in ("chunk", "document")}


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m docload.train_classifier",
                                description="Fine-tune IndicBERT-v3 as the department classifier (LoRA).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf-dir", help="Folder with one sub-folder of PDFs per department")
    src.add_argument("--csv", help="CSV with text, department and source_file columns")
    p.add_argument("--save-csv", help="With --pdf-dir: also write the extracted chunks here")
    p.add_argument("--output", default="models/department_classifier", help="Where to save the classifier")

    m = p.add_argument_group("model")
    m.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                   help="IndicBERT-v3 checkpoint (4B, or ai4bharat/IndicBERT-v3-1B / -270M for smaller GPUs)")
    m.add_argument("--revision", default=None, help="Pin a commit of the base model (recommended)")
    m.add_argument("--max-length", type=int, default=256)
    m.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    m.add_argument("--load-in-4bit", action="store_true", help="QLoRA: 4-bit base weights (needs bitsandbytes)")
    m.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    m.add_argument("--allow-causal", action="store_true", help=argparse.SUPPRESS)
    m.add_argument("--cpu", action="store_true", help="Force CPU (smoke tests only)")

    lo = p.add_argument_group("LoRA")
    lo.add_argument("--lora-r", type=int, default=16)
    lo.add_argument("--lora-alpha", type=int, default=32)
    lo.add_argument("--lora-dropout", type=float, default=0.05)
    lo.add_argument("--lora-targets", default=None, help="Override the target-module regex")

    t = p.add_argument_group("training")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--eval-batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4, help="LoRA learning rate")
    t.add_argument("--head-lr", type=float, default=1e-3, help="Classification head learning rate")
    t.add_argument("--warmup-ratio", type=float, default=0.06)
    t.add_argument("--head-dropout", type=float, default=0.1)
    t.add_argument("--class-weights", default="balanced", choices=["balanced", "none"])
    t.add_argument("--val-fraction", type=float, default=0.15)
    t.add_argument("--test-fraction", type=float, default=0.15)
    t.add_argument("--patience", type=int, default=2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--log-every", type=int, default=10)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.save_csv and not args.pdf_dir:
        raise SystemExit("--save-csv only applies with --pdf-dir")
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
