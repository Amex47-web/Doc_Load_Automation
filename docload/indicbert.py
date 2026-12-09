"""Department classifier on top of IndicBERT-v3 (bidirectional Gemma-3).

IndicBERT-v3 ships only a masked-next-token-prediction head
(``AutoModelForCausalLM`` with ``trust_remote_code``), so there is no
``AutoModelForSequenceClassification`` for it. This module adds one:

    backbone (LoRA-adapted) -> mean pooling over real tokens -> dropout -> linear head

A trained classifier is saved as a folder that ``docload.classify`` loads
automatically:

    docload_classifier.json   base model id + pinned revision, labels, max length
    adapter/                  LoRA weights (peft)
    head.safetensors          classification head
    tokenizer files

The base model weights are not copied; they are loaded from the Hugging Face
cache (or downloaded) at the revision recorded during training.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

log = logging.getLogger(__name__)

META_FILE = "docload_classifier.json"
HEAD_FILE = "head.safetensors"
ADAPTER_DIR = "adapter"
FORMAT = "docload-indicbert-classifier/1"

# Attention and MLP projections of the language model. The negative lookahead
# keeps LoRA out of a vision tower, should the checkpoint carry one.
LORA_TARGETS = r"^(?!.*(vision|multi_modal)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass
class ClassifierMeta:
    base_model: str
    revision: str | None
    labels: list[str]
    max_length: int
    hidden_size: int
    backbone_call: str  # "decoder" or "full" (see Backbone)
    bidirectional: bool
    format: str = FORMAT
    lora: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    def save(self, folder: Path) -> None:
        (folder / META_FILE).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "ClassifierMeta":
        data = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"Unsupported classifier format: {data.get('format')!r}")
        return cls(**data)


def is_indicbert_classifier(folder: str | Path) -> bool:
    return (Path(folder).expanduser() / META_FILE).is_file()


# ---------------------------------------------------------------- backbone


class Backbone:
    """Returns the final hidden states of the base model.

    ``decoder``: call the inner text model directly (cheapest).
    ``full``:    call the whole MNTP model with ``output_hidden_states`` and
                 only the last position's logits, for when the bidirectional
                 attention lives in the wrapper rather than the inner model.
    """

    def __init__(self, lm: nn.Module, call: str):
        self.lm = lm
        self.call = call
        self.decoder = lm.get_decoder() if call == "decoder" else None

    def hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.call == "decoder":
            out = self.decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        try:
            out = self.lm(**kwargs, logits_to_keep=1)
        except TypeError:  # custom forward without logits_to_keep
            out = self.lm(**kwargs)
        return out.hidden_states[-1]


@torch.no_grad()
def _probe(backbone: Backbone, tokenizer, device) -> tuple[bool, int]:
    """Check that attention is bidirectional: changing the *last* token must
    change the *first* token's hidden state. Also returns the hidden size."""
    ids = tokenizer("Kochi Metro Rail tender notice for station maintenance work",
                    add_special_tokens=False, return_tensors="pt")["input_ids"][:, :8].to(device)
    if ids.shape[1] < 3:
        raise ValueError("Tokenizer produced too few tokens for the attention probe")
    mask = torch.ones_like(ids)
    changed = ids.clone()
    changed[0, -1] = ids[0, 0] if ids[0, -1] != ids[0, 0] else ids[0, 1]
    first = backbone.hidden_states(ids, mask)[0, 0].float()
    second = backbone.hidden_states(changed, mask)[0, 0].float()
    return bool((first - second).abs().max() > 1e-3), int(first.shape[-1])


def choose_backbone_call(lm: nn.Module, tokenizer, device) -> tuple[str, bool, int]:
    """Pick the cheapest way to call the model that is actually bidirectional."""
    was_training = lm.training
    lm.eval()
    try:
        result = None
        for call in ("decoder", "full"):
            try:
                bidirectional, hidden = _probe(Backbone(lm, call), tokenizer, device)
            except Exception as exc:  # e.g. no get_decoder() on a custom class
                log.debug("Backbone call %r failed: %s", call, exc)
                continue
            if bidirectional:
                return call, True, hidden
            result = result or (call, False, hidden)
        if result is None:
            raise RuntimeError("Could not run the base model to read its hidden states")
        return result
    finally:
        lm.train(was_training)


def load_base_model(base_model: str, revision: str | None, dtype: torch.dtype, load_in_4bit: bool = False,
                    device: str | None = None):
    from transformers import AutoModelForCausalLM

    kwargs: dict = dict(trust_remote_code=True, revision=revision, dtype=dtype)
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": 0}
    lm = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if not load_in_4bit and device:
        lm.to(device)
    if hasattr(lm, "config"):
        lm.config.use_cache = False
    return lm


def resolved_revision(lm: nn.Module, requested: str | None) -> str | None:
    """The exact commit the weights (and remote code) came from, if known."""
    return getattr(lm.config, "_commit_hash", None) or requested


# -------------------------------------------------------------- classifier


@dataclass
class ClassifierOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class IndicBertClassifier(nn.Module):
    def __init__(self, lm: nn.Module, backbone_call: str, hidden_size: int, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.lm = lm  # registered so .to()/.train()/.parameters() cover it
        self.backbone_call = backbone_call
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, num_labels)  # kept in float32

    @property
    def backbone(self) -> Backbone:
        return Backbone(self.lm, self.backbone_call)

    def pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone.hidden_states(input_ids, attention_mask).float()
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, labels=None, class_weights=None, **_ignored) -> ClassifierOutput:
        pooled = self.pooled(input_ids, attention_mask)
        logits = self.head(self.dropout(pooled.to(self.head.weight.dtype)))
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels, weight=class_weights)
        return ClassifierOutput(logits=logits, loss=loss)


# ----------------------------------------------------------- save / load


def save_classifier(model: IndicBertClassifier, tokenizer, meta: ClassifierMeta, folder: Path) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    model.lm.save_pretrained(folder / ADAPTER_DIR)  # PeftModel: saves the adapter only
    save_file({k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()}, folder / HEAD_FILE)
    tokenizer.save_pretrained(folder)
    meta.save(folder)


def default_dtype(device: str, requested: str = "auto") -> torch.dtype:
    if requested != "auto":
        return getattr(torch, requested)
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_classifier(folder: str | Path, device: str, dtype: str = "auto"):
    """Load a saved classifier for inference.

    Returns ``(tokenizer, model, labels, max_length)``; ``model(**inputs).logits``
    gives class scores, like a transformers sequence-classification model.
    """
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    folder = Path(folder).expanduser()
    meta = ClassifierMeta.load(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    lm = load_base_model(meta.base_model, meta.revision, default_dtype(device, dtype))
    lm = PeftModel.from_pretrained(lm, folder / ADAPTER_DIR).merge_and_unload()

    model = IndicBertClassifier(lm, meta.backbone_call, meta.hidden_size, len(meta.labels))
    model.head.load_state_dict(load_file(folder / HEAD_FILE))
    model.to(device).eval()
    return tokenizer, model, meta.labels, meta.max_length
