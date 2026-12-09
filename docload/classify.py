"""Department classification with the fine-tuned transformer model."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .config import get_settings

log = logging.getLogger(__name__)


class ClassifierUnavailable(RuntimeError):
    pass


@dataclass
class Classification:
    department: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    settings = get_settings()
    source = settings.classifier_model
    looks_local = source.startswith((".", "/", "~")) or Path(source).is_absolute() or "\\" in source
    if looks_local and not Path(source).expanduser().exists():
        raise ClassifierUnavailable(
            f"Classifier model not found at '{source}'. Put the fine-tuned model there "
            "or set CLASSIFIER_MODEL to its path / Hugging Face id."
        )
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    from . import indicbert

    if indicbert.is_indicbert_classifier(source):
        # Trained with `python -m docload.train_classifier` (IndicBERT-v3 + LoRA + head).
        try:
            tokenizer, model, labels, max_length = indicbert.load_classifier(source, device, settings.classifier_dtype)
        except Exception as exc:
            raise ClassifierUnavailable(f"Could not load IndicBERT classifier '{source}': {exc}") from exc
        log.info("Loaded IndicBERT-v3 classifier from %s on %s with labels %s", source, device, labels)
        return tokenizer, model, device, labels, max_length

    try:
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source)
    except Exception as exc:
        raise ClassifierUnavailable(f"Could not load classifier '{source}': {exc}") from exc

    model.to(device).eval()

    labels = _labels(model.config.id2label, model.config.num_labels, settings.departments)
    log.info("Loaded classifier from %s on %s with labels %s", source, device, labels)
    return tokenizer, model, device, labels, 256


def _labels(id2label: dict, num_labels: int, fallback: list[str]) -> list[str]:
    names = [str(id2label.get(i, id2label.get(str(i), ""))) for i in range(num_labels)]
    if all(names) and not any(re.fullmatch(r"LABEL_\d+", n) for n in names):
        return [n.strip() for n in names]
    if len(fallback) != num_labels:
        raise ClassifierUnavailable(
            f"Model has {num_labels} labels but DEPARTMENTS lists {len(fallback)}: {fallback}. "
            "Set DEPARTMENTS in .env to the label names in id order."
        )
    return fallback


@lru_cache(maxsize=1)
def is_available() -> bool:
    """Load once; a missing model is reported once instead of on every document."""
    try:
        _load()
        return True
    except ClassifierUnavailable as exc:
        log.warning("%s", exc)
        return False


def classify_chunks(chunks: list[str], batch_size: int = 16) -> Classification:
    """Classify a document from its chunks by averaging class probabilities."""
    import torch

    tokenizer, model, device, labels, max_length = _load()
    if not chunks:
        return Classification("Unknown", 0.0)

    totals = torch.zeros(len(labels))
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits.float(), dim=-1).cpu()
        totals += probs.sum(dim=0)

    mean = totals / len(chunks)
    scores = {label: round(float(p), 4) for label, p in zip(labels, mean)}
    best = int(mean.argmax())
    return Classification(labels[best], round(float(mean[best]), 4), scores)
