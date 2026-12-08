import pytest

from docload.text_utils import chunk_by_tokens, clean_text, detect_language, split_sentences


class WordTokenizer:
    """Stand-in tokenizer: one token per word."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def decode(self, ids, **_):
        inverse = {v: k for k, v in self.vocab.items()}
        return " ".join(inverse[i] for i in ids)


def test_clean_text_collapses_whitespace_and_keeps_malayalam():
    assert clean_text("  Hello\n\n world\x07 ") == "Hello world"
    assert clean_text("അവസാന   തീയതി") == "അവസാന തീയതി"


@pytest.mark.parametrize(
    "text,expected",
    [("Payment due on Monday", "en"), ("പണം അടയ്ക്കേണ്ട അവസാന തീയതി", "ml"), ("Tender ടെണ്ടർ notice അറിയിപ്പ് ok", "mixed")],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_chunks_respect_limit_and_overlap():
    tok = WordTokenizer()
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_by_tokens(text, tok, max_tokens=10, overlap=2)
    assert all(len(c.split()) <= 10 for c in chunks)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]  # overlap
    assert chunks[-1].split()[-1] == "w24"  # nothing lost at the end


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_by_tokens("a b c", WordTokenizer(), max_tokens=5, overlap=5)


def test_split_sentences():
    assert split_sentences("One. Two? Three") == ["One.", "Two?", "Three"]
