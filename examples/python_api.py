"""Minimal Python API example for token-lab."""

from token_lab import analyze_corpora, detect_undertrained, train_bpe
from token_lab.corpora import combined_training_text, load_bundled_corpora


def main() -> None:
    tokenizer = train_bpe([combined_training_text()], vocab_size=400)
    sample = "Olá, mundo! def hello(): return 'ok' 🚀"
    ids = tokenizer.encode(sample)
    assert tokenizer.decode(ids) == sample

    report = analyze_corpora(tokenizer, load_bundled_corpora(), baseline="english")
    print(report.to_terminal())

    findings = detect_undertrained(tokenizer, list(load_bundled_corpora().values()))
    print(findings.to_terminal(limit=10))


if __name__ == "__main__":
    main()
