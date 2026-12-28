"""Real CPU benchmarks for training and encode/decode throughput."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from token_lab.analyzer import analyze_corpora
from token_lab.bpe import train_bpe
from token_lab.corpora import combined_training_text, load_bundled_corpora


@dataclass
class BenchResult:
    vocab_size: int
    train_seconds: float
    encode_seconds: float
    decode_seconds: float
    n_chars: int
    n_bytes: int
    n_tokens: int
    encode_chars_per_sec: float
    encode_tokens_per_sec: float
    decode_tokens_per_sec: float
    analysis: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    def to_terminal(self) -> str:
        lines = [
            "CPU benchmark",
            f"  vocab_size:            {self.vocab_size}",
            f"  train_seconds:         {self.train_seconds:.4f}",
            f"  encode_seconds:        {self.encode_seconds:.4f}",
            f"  decode_seconds:        {self.decode_seconds:.4f}",
            f"  chars:                 {self.n_chars}",
            f"  bytes:                 {self.n_bytes}",
            f"  tokens:                {self.n_tokens}",
            f"  encode_chars_per_sec:  {self.encode_chars_per_sec:.1f}",
            f"  encode_tokens_per_sec: {self.encode_tokens_per_sec:.1f}",
            f"  decode_tokens_per_sec: {self.decode_tokens_per_sec:.1f}",
            "",
            "Fertility / compression on bundled corpora",
        ]
        for lang in self.analysis.get("languages", []):
            lines.append(
                "  {name}: fertility={fert:.3f} bytes/token={bpt:.3f} "
                "chars/token={cpt:.3f} split={split:.1%} tax={tax}".format(
                    name=lang["name"],
                    fert=lang["fertility"],
                    bpt=lang["bytes_per_token"],
                    cpt=lang["chars_per_token"],
                    split=lang["split_rate"],
                    tax=(
                        "n/a"
                        if lang.get("token_tax_vs_baseline") is None
                        else f"{lang['token_tax_vs_baseline']:.3f}"
                    ),
                )
            )
        return "\n".join(lines) + "\n"


def run_benchmark(
    *,
    vocab_size: int = 512,
    pattern: str = "gpt2",
    repeats: int = 3,
    text: str | None = None,
) -> BenchResult:
    """Train on bundled multilingual + code text and time encode/decode on CPU."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    corpora = load_bundled_corpora()
    train_text = text if text is not None else combined_training_text()

    t0 = time.perf_counter()
    tokenizer = train_bpe([train_text], vocab_size=vocab_size, pattern=pattern)
    train_seconds = time.perf_counter() - t0

    # Warm-up so the timed loop measures steady encode/decode work.
    warm_ids = tokenizer.encode(train_text)
    tokenizer.decode(warm_ids)

    encode_seconds = 0.0
    decode_seconds = 0.0
    ids: list[int] = []
    for _ in range(repeats):
        t1 = time.perf_counter()
        ids = tokenizer.encode(train_text)
        encode_seconds += time.perf_counter() - t1
        t2 = time.perf_counter()
        tokenizer.decode(ids)
        decode_seconds += time.perf_counter() - t2
    encode_seconds /= repeats
    decode_seconds /= repeats

    n_chars = len(train_text)
    n_bytes = len(train_text.encode("utf-8"))
    n_tokens = len(ids)
    report = analyze_corpora(tokenizer, corpora, baseline="english")
    return BenchResult(
        vocab_size=tokenizer.vocab_size,
        train_seconds=train_seconds,
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        n_chars=n_chars,
        n_bytes=n_bytes,
        n_tokens=n_tokens,
        encode_chars_per_sec=(n_chars / encode_seconds) if encode_seconds else 0.0,
        encode_tokens_per_sec=(n_tokens / encode_seconds) if encode_seconds else 0.0,
        decode_tokens_per_sec=(n_tokens / decode_seconds) if decode_seconds else 0.0,
        analysis=report.to_dict(),
    )
