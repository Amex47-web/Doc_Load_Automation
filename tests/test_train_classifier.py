"""Offline tests for the IndicBERT-v3 fine-tuning script.

A tiny, randomly initialised Gemma-3 model stands in for IndicBERT-v3-4B, so
the whole path (data -> split -> LoRA training -> save -> load in the pipeline's
classifier) runs in seconds without downloads. The tiny model is causal, hence
--allow-causal; the real model is checked for bidirectional attention.
"""
import csv

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from docload import classify, config  # noqa: E402
from docload.indicbert import ClassifierMeta, is_indicbert_classifier  # noqa: E402
from docload.train_classifier import (Example, classification_metrics, grouped_split, load_csv,  # noqa: E402
                                      main)

TEXTS = {
    "Finance": "budget payment invoice audit funds cost amount rupees",
    "HR": "staff leave recruitment salary employee training attendance",
    "Operations": "train schedule station service passengers timetable platform",
}


def _examples(docs_per_label=6, chunks_per_doc=4):
    out = []
    for label, words in TEXTS.items():
        for d in range(docs_per_label):
            for c in range(chunks_per_doc):
                out.append(Example(f"{words} document {d} part {c}", label, f"{label}/doc{d}.pdf"))
    return out


def test_split_keeps_documents_together_and_covers_every_department():
    train, val, test = grouped_split(_examples(), val_fraction=0.2, test_fraction=0.2, seed=1)
    groups = [{e.group for e in part} for part in (train, val, test)]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    for part in (train, val, test):
        assert {e.label for e in part} == set(TEXTS)


def test_split_puts_tiny_departments_in_training_only():
    examples = _examples() + [Example("rare department text here", "Legal", "Legal/only.pdf")]
    train, val, test = grouped_split(examples, 0.2, 0.2, seed=1)
    assert any(e.label == "Legal" for e in train)
    assert not any(e.label == "Legal" for e in val + test)


def test_metrics():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["A", "B"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["A"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
    assert m["confusion"]["matrix"] == [[1, 1], [0, 2]]
    assert m["macro_f1"] == 0.7333


def test_load_csv_accepts_notebook_format(tmp_path):
    path = tmp_path / "chunks.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_file", "department", "page", "chunk_index", "text"])
        w.writerow(["a.pdf", "Finance", 1, 0, "The budget for station repairs is Rs. 5 lakh."])
        w.writerow(["a.pdf", "Finance", 1, 1, "short"])  # dropped: too short
    assert load_csv(path) == [Example("The budget for station repairs is Rs. 5 lakh.", "Finance", "a.pdf")]


@pytest.fixture
def tiny_base_model(tmp_path):
    """A 2-layer Gemma-3 text model and word-level tokenizer saved like a Hub checkpoint."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast

    words = sorted({w for text in TEXTS.values() for w in text.split()} |
                   {"document", "part", "kochi", "metro", "rail", "tender", "notice", "for", "station",
                    "maintenance", "work"} | {str(i) for i in range(10)})
    specials = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]
    vocab = {tok: i for i, tok in enumerate(specials + words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.normalizer = normalizers.Lowercase()
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
                                        bos_token="<bos>", eos_token="<eos>", mask_token="<mask>")

    cfg = Gemma3TextConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=256,
                           sliding_window=64, pad_token_id=0, bos_token_id=2, eos_token_id=3)
    torch.manual_seed(0)
    folder = tmp_path / "tiny-indicbert"
    Gemma3ForCausalLM(cfg).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


def test_train_save_and_classify_end_to_end(tmp_path, tiny_base_model, isolated_settings):
    data = tmp_path / "train.csv"
    with open(data, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_file", "department", "text"])
        for ex in _examples():
            w.writerow([ex.group, ex.label, ex.text])
    out = tmp_path / "department_classifier"

    main(["--csv", str(data), "--base-model", str(tiny_base_model), "--output", str(out), "--cpu",
          "--allow-causal", "--epochs", "3", "--batch-size", "4", "--grad-accum", "1", "--lora-r", "4",
          "--lr", "5e-3", "--head-lr", "5e-2", "--max-length", "32", "--no-gradient-checkpointing"])

    assert is_indicbert_classifier(out)
    meta = ClassifierMeta.load(out)
    assert meta.labels == sorted(TEXTS)
    assert meta.hidden_size == 32
    assert (out / "adapter" / "adapter_config.json").is_file()
    assert (out / "training_metrics.json").is_file()
    assert meta.metrics["validation"]["chunk"]["count"] > 0

    # The pipeline's classifier picks the trained folder up as-is.
    config.override_settings(**{**isolated_settings.__dict__, "classifier_model": str(out)})
    classify._load.cache_clear()
    classify.is_available.cache_clear()
    try:
        assert classify.is_available()
        result = classify.classify_chunks([TEXTS["HR"] + " document 9 part 1"] * 3)
        assert result.department in TEXTS
        assert set(result.scores) == set(TEXTS)
        assert abs(sum(result.scores.values()) - 1.0) < 1e-3
    finally:
        classify._load.cache_clear()
        classify.is_available.cache_clear()
