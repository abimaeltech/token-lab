"""Behavioral tests for byte-level BPE training, encode/decode, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from token_lab.bpe import BPETokenizer, train_bpe
from token_lab.patterns import compile_pattern, pretokenize

ROUNDTRIP_SAMPLES = [
    "",
    "hello",
    "The quick brown fox jumps over the lazy dog.",
    "Não, você também precisa de coração, órgão e avaliação.",
    "Português: ção, ã, õ, é, ü, ç, à, ó.",
    "emoji mix: 🚀🔥✨ — tokenizer 💬",
    "def foo(x: int) -> str:\n    return f'value={x}'\n",
    "export function add(a: number, b: number): number { return a + b; }\n",
    "tabs\tand\nnewlines\r\nand  double  spaces",
    "mixed 中文 العربية हिन्दी português",
    "<|endoftext|>hello<|pad|>",
]


def test_pretokenize_is_lossless():
    pattern = compile_pattern("gpt2")
    for sample in ROUNDTRIP_SAMPLES:
        pieces = pretokenize(sample, pattern)
        assert "".join(pieces) == sample


@pytest.mark.parametrize("sample", ROUNDTRIP_SAMPLES)
def test_lossless_roundtrip(trained_tokenizer, sample):
    ids = trained_tokenizer.encode(sample)
    decoded = trained_tokenizer.decode(ids)
    assert decoded == sample


def test_empty_string_roundtrip(trained_tokenizer):
    assert trained_tokenizer.encode("") == []
    assert trained_tokenizer.decode([]) == ""


def test_byte_level_covers_unseen_unicode():
    tok = train_bpe(["hello world hello world"], vocab_size=280, min_frequency=1)
    sample = "こんにちは世界 🌍 café"
    assert tok.decode(tok.encode(sample)) == sample


def test_training_is_deterministic():
    corpus = ["banana bandana banana band", "the cat sat on the mat"]
    a = train_bpe(corpus, vocab_size=300, min_frequency=1)
    b = train_bpe(corpus, vocab_size=300, min_frequency=1)
    assert a.merges == b.merges
    assert a.encode("banana") == b.encode("banana")


def test_frequent_pair_is_merged_first():
    # "aa" is overwhelmingly frequent, so the first merge should be (ord('a'), ord('a')).
    tok = train_bpe(["aaaaaaaaaa " * 20], vocab_size=260, pattern="none", min_frequency=1)
    assert tok.merges, "expected at least one merge"
    assert tok.merges[0] == (ord("a"), ord("a"))


def test_special_tokens_are_atomic(trained_tokenizer):
    text = "alpha<|endoftext|>beta<|pad|>"
    ids = trained_tokenizer.encode(text)
    assert trained_tokenizer.special_to_id["<|endoftext|>"] in ids
    assert trained_tokenizer.special_to_id["<|pad|>"] in ids
    assert trained_tokenizer.decode(ids) == text


def test_disallowed_special_raises(trained_tokenizer):
    with pytest.raises(ValueError, match="Disallowed special token"):
        trained_tokenizer.encode("hello <|endoftext|>", allowed_special=False)


def test_encode_batch_matches_encode(trained_tokenizer):
    texts = ["hello", "coração", "def f(): pass"]
    assert trained_tokenizer.encode_batch(texts) == [trained_tokenizer.encode(t) for t in texts]


def test_save_load_fidelity(trained_tokenizer, tmp_path: Path):
    path = tmp_path / "tok.json"
    trained_tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == trained_tokenizer.merges
    assert loaded.special_tokens == trained_tokenizer.special_tokens
    assert loaded.pattern == trained_tokenizer.pattern
    sample = "Olá, mundo! def tokenize(s): return s 🚀"
    assert loaded.encode(sample) == trained_tokenizer.encode(sample)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == "token-lab-v1"
    assert payload["vocab_size"] == trained_tokenizer.vocab_size
    assert "merges" in payload and "vocab" in payload


def test_cl100k_and_whitespace_patterns_roundtrip():
    corpus = ["hello, world! 12345\nnext line português ção"]
    for pattern in ("cl100k", "whitespace", "none"):
        tok = train_bpe(corpus, vocab_size=300, pattern=pattern, min_frequency=1)
        sample = "Olá, 12345\ncode_name 🚀"
        assert tok.decode(tok.encode(sample)) == sample


def test_vocab_size_validation():
    with pytest.raises(ValueError):
        train_bpe(["abc"], vocab_size=10)
    with pytest.raises(ValueError):
        train_bpe(["abc"], vocab_size=256, special_tokens=["<|endoftext|>"])


def test_decode_unknown_id_raises(trained_tokenizer):
    with pytest.raises(KeyError):
        trained_tokenizer.decode([10**9])


def test_merge_expansion_matches_token_bytes(trained_tokenizer):
    for token_id in range(trained_tokenizer.merge_base, trained_tokenizer.vocab_size):
        ancestors = trained_tokenizer.expand_ancestors(token_id)
        rebuilt = b"".join(trained_tokenizer.token_bytes(a) for a in ancestors)
        assert rebuilt == trained_tokenizer.token_bytes(token_id)
