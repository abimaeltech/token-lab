"""Multilingual fertility, compression, and vocabulary utilization analysis."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from token_lab.bpe import BPETokenizer

WORD_RE = re.compile(r"\S+", flags=re.UNICODE)


@dataclass
class LanguageMetrics:
    name: str
    n_chars: int
    n_bytes: int
    n_words: int
    n_tokens: int
    fertility: float
    bytes_per_token: float
    chars_per_token: float
    split_rate: float
    n_split_words: int
    unique_tokens: int
    vocab_utilization: float
    token_length_hist: dict[str, int]
    mean_token_bytes: float
    token_tax_vs_baseline: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisReport:
    tokenizer_vocab_size: int
    baseline: str | None
    languages: list[LanguageMetrics] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer_vocab_size": self.tokenizer_vocab_size,
            "baseline": self.baseline,
            "languages": [lang.to_dict() for lang in self.languages],
            "metadata": dict(self.metadata),
        }

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    def to_markdown(self) -> str:
        lines = [
            "# Tokenizer fertility and compression report",
            "",
            f"- Vocabulary size: **{self.tokenizer_vocab_size}**",
        ]
        if self.baseline:
            lines.append(f"- Baseline language: **{self.baseline}**")
        lines.extend(
            [
                "",
                "| Language | Words | Tokens | Fertility | Bytes/token | Chars/token | Split rate | Token tax | Vocab util. |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for lang in self.languages:
            tax = "—" if lang.token_tax_vs_baseline is None else f"{lang.token_tax_vs_baseline:.3f}"
            lines.append(
                f"| {lang.name} | {lang.n_words} | {lang.n_tokens} | {lang.fertility:.3f} | {lang.bytes_per_token:.3f} | {lang.chars_per_token:.3f} | "
                f"{lang.split_rate:.1%} | {tax} | {lang.vocab_utilization:.1%} |"
            )
        lines.append("")
        for lang in self.languages:
            lines.append(f"## {lang.name} token length distribution (bytes)")
            lines.append("")
            if not lang.token_length_hist:
                lines.append("_No tokens produced._")
            else:
                lines.append("| Bytes | Count |")
                lines.append("|---:|---:|")
                for length, count in lang.token_length_hist.items():
                    lines.append(f"| {length} | {count} |")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def to_terminal(self) -> str:
        lines = [
            "Tokenizer analysis",
            f"  vocab_size: {self.tokenizer_vocab_size}",
        ]
        if self.baseline:
            lines.append(f"  baseline:   {self.baseline}")
        lines.append("")
        header = (
            f"{'language':<16} {'words':>8} {'tokens':>8} {'fert':>8} "
            f"{'B/tok':>8} {'C/tok':>8} {'split':>8} {'tax':>8} {'util':>8}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for lang in self.languages:
            tax = (
                "n/a" if lang.token_tax_vs_baseline is None else f"{lang.token_tax_vs_baseline:.3f}"
            )
            lines.append(
                f"{lang.name:<16} {lang.n_words:8d} {lang.n_tokens:8d} {lang.fertility:8.3f} "
                f"{lang.bytes_per_token:8.3f} {lang.chars_per_token:8.3f} "
                f"{lang.split_rate:8.1%} {tax:>8} {lang.vocab_utilization:8.1%}"
            )
        lines.append("")
        for lang in self.languages:
            hist = ", ".join(f"{k}B:{v}" for k, v in lang.token_length_hist.items())
            lines.append(f"{lang.name} token lengths: {hist or '(none)'}")
            lines.append(
                f"  chars={lang.n_chars} bytes={lang.n_bytes} "
                f"unique_tokens={lang.unique_tokens} mean_token_bytes={lang.mean_token_bytes:.3f}"
            )
        return "\n".join(lines) + "\n"


def _safe_div(numer: float, denom: float) -> float:
    if denom == 0:
        return 0.0
    return numer / denom


def _length_histogram(tokenizer: BPETokenizer, ids: Sequence[int]) -> dict[str, int]:
    hist: Counter[int] = Counter()
    for token_id in ids:
        if token_id in tokenizer.id_to_special:
            hist[len(tokenizer.token_bytes(token_id))] += 1
        else:
            hist[len(tokenizer.id_to_bytes[token_id])] += 1
    return {str(length): hist[length] for length in sorted(hist)}


def analyze_text(
    tokenizer: BPETokenizer,
    text: str,
    *,
    name: str = "corpus",
) -> LanguageMetrics:
    """Measure fertility and compression of *tokenizer* on a single text."""
    ids = tokenizer.encode(text, allowed_special=True)
    words = WORD_RE.findall(text)
    n_words = len(words)
    n_tokens = len(ids)
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))

    n_split = 0
    for word in words:
        word_ids = tokenizer.encode(word, allowed_special=False)
        if len(word_ids) > 1:
            n_split += 1

    unique = set(ids)
    token_byte_lens = [len(tokenizer.token_bytes(token_id)) for token_id in ids]
    mean_token_bytes = _safe_div(sum(token_byte_lens), len(token_byte_lens))

    return LanguageMetrics(
        name=name,
        n_chars=n_chars,
        n_bytes=n_bytes,
        n_words=n_words,
        n_tokens=n_tokens,
        fertility=_safe_div(n_tokens, n_words),
        bytes_per_token=_safe_div(n_bytes, n_tokens),
        chars_per_token=_safe_div(n_chars, n_tokens),
        split_rate=_safe_div(n_split, n_words),
        n_split_words=n_split,
        unique_tokens=len(unique),
        vocab_utilization=_safe_div(len(unique), tokenizer.vocab_size),
        token_length_hist=_length_histogram(tokenizer, ids),
        mean_token_bytes=mean_token_bytes,
    )


def analyze_corpora(
    tokenizer: BPETokenizer,
    corpora: Mapping[str, str],
    *,
    baseline: str | None = "english",
    metadata: Mapping[str, Any] | None = None,
) -> AnalysisReport:
    """Analyze several named corpora and compute token tax against *baseline*."""
    if not corpora:
        raise ValueError("at least one corpus is required")

    metrics = [analyze_text(tokenizer, text, name=name) for name, text in corpora.items()]
    baseline_key = None
    if baseline:
        lowered = {m.name.lower(): m for m in metrics}
        if baseline.lower() in lowered:
            baseline_key = lowered[baseline.lower()].name
        elif baseline in corpora:
            baseline_key = baseline

    baseline_fert = None
    if baseline_key is not None:
        for item in metrics:
            if item.name == baseline_key:
                baseline_fert = item.fertility
                break

    if baseline_fert is not None:
        for item in metrics:
            item.token_tax_vs_baseline = _safe_div(item.fertility, baseline_fert)

    return AnalysisReport(
        tokenizer_vocab_size=tokenizer.vocab_size,
        baseline=baseline_key,
        languages=metrics,
        metadata=dict(metadata or {}),
    )


def load_named_corpora(specs: Sequence[str]) -> dict[str, str]:
    """Parse `name=path` or bare `path` corpus specs into a name->text mapping."""
    corpora: dict[str, str] = {}
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
            name = name.strip()
            path = path.strip()
        else:
            path = spec
            name = Path(path).stem
        if not name:
            raise ValueError(f"Invalid corpus spec: {spec!r}")
        corpora[name] = Path(path).read_text(encoding="utf-8")
    return corpora
