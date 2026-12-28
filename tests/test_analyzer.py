"""Fertility, compression, and token-tax math."""

from __future__ import annotations

from token_lab.analyzer import analyze_corpora, analyze_text
from token_lab.bpe import train_bpe


def test_fertility_and_compression_math():
    tok = train_bpe(["one two three one two three"], vocab_size=280, min_frequency=1)
    text = "one two three"
    metrics = analyze_text(tok, text, name="toy")
    ids = tok.encode(text)
    assert metrics.n_words == 3
    assert metrics.n_tokens == len(ids)
    assert metrics.n_chars == len(text)
    assert metrics.n_bytes == len(text.encode("utf-8"))
    assert metrics.fertility == metrics.n_tokens / metrics.n_words
    assert metrics.bytes_per_token == metrics.n_bytes / metrics.n_tokens
    assert metrics.chars_per_token == metrics.n_chars / metrics.n_tokens
    assert 0.0 <= metrics.split_rate <= 1.0
    assert metrics.unique_tokens == len(set(ids))


def test_empty_text_metrics_are_zero():
    tok = train_bpe(["hello hello"], vocab_size=270, min_frequency=1)
    metrics = analyze_text(tok, "", name="empty")
    assert metrics.n_tokens == 0
    assert metrics.fertility == 0.0
    assert metrics.bytes_per_token == 0.0
    assert metrics.split_rate == 0.0


def test_token_tax_relative_to_english(trained_tokenizer, bundled_corpora):
    report = analyze_corpora(trained_tokenizer, bundled_corpora, baseline="english")
    by_name = {item.name: item for item in report.languages}
    assert set(by_name) == {"english", "portuguese", "code"}
    assert by_name["english"].token_tax_vs_baseline == 1.0
    assert by_name["portuguese"].token_tax_vs_baseline == (
        by_name["portuguese"].fertility / by_name["english"].fertility
    )
    markdown = report.to_markdown()
    terminal = report.to_terminal()
    payload = report.to_dict()
    assert "portuguese" in markdown
    assert "fertility" in terminal.lower() or "fert" in terminal
    assert payload["baseline"] == "english"


def test_portuguese_and_code_are_measured(trained_tokenizer, bundled_corpora):
    report = analyze_corpora(trained_tokenizer, bundled_corpora, baseline="english")
    for item in report.languages:
        assert item.n_tokens > 0
        assert item.n_words > 0
        assert item.bytes_per_token > 0
        assert item.token_length_hist
