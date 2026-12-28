"""Undertrained, unused, unreachable, and glitch-like token diagnostics."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from token_lab.bpe import BYTE_VOCAB_SIZE, BPETokenizer


@dataclass
class TokenFinding:
    token_id: int
    display: str
    hex: str
    category: str
    frequency: int
    substring_count: int
    detail: str
    parents: list[int] | None = None
    parent_frequencies: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionReport:
    vocab_size: int
    corpus_tokens: int
    unused_count: int
    rare_count: int
    unreachable_count: int
    byte_fragment_count: int
    merge_shadowed_count: int
    findings: list[TokenFinding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "corpus_tokens": self.corpus_tokens,
            "unused_count": self.unused_count,
            "rare_count": self.rare_count,
            "unreachable_count": self.unreachable_count,
            "byte_fragment_count": self.byte_fragment_count,
            "merge_shadowed_count": self.merge_shadowed_count,
            "thresholds": dict(self.thresholds),
            "summary": dict(self.summary),
            "findings": [item.to_dict() for item in self.findings],
        }

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    def to_markdown(self) -> str:
        lines = [
            "# Undertrained token report",
            "",
            f"- Vocabulary size: **{self.vocab_size}**",
            f"- Corpus tokens: **{self.corpus_tokens}**",
            f"- Unused: **{self.unused_count}**",
            f"- Rare / tail: **{self.rare_count}**",
            f"- Unreachable / orphan: **{self.unreachable_count}**",
            f"- Byte-fragment anomalies: **{self.byte_fragment_count}**",
            f"- Merge-shadowed (glitch-like): **{self.merge_shadowed_count}**",
            "",
            "## Actionable summary",
            "",
        ]
        for key, value in self.summary.items():
            lines.append(f"- {key}: {value}")
        lines.extend(["", "## Findings", ""])
        if not self.findings:
            lines.append("_No tokens matched the configured risk criteria._")
            lines.append("")
            return "\n".join(lines)
        lines.append("| ID | Token | Category | Freq | Substrings | Detail |")
        lines.append("|---:|---|---|---:|---:|---|")
        for item in self.findings:
            display = item.display.replace("|", "\\|")
            lines.append(
                f"| {item.token_id} | `{display}` | {item.category} | "
                f"{item.frequency} | {item.substring_count} | {item.detail} |"
            )
        lines.append("")
        return "\n".join(lines)

    def to_terminal(self, *, limit: int = 40) -> str:
        lines = [
            "Undertrained token detection",
            f"  vocab_size:            {self.vocab_size}",
            f"  corpus_tokens:         {self.corpus_tokens}",
            f"  unused:                {self.unused_count}",
            f"  rare/tail:             {self.rare_count}",
            f"  unreachable/orphan:    {self.unreachable_count}",
            f"  byte-fragment:         {self.byte_fragment_count}",
            f"  merge-shadowed:        {self.merge_shadowed_count}",
            "",
            "Summary",
        ]
        for key, value in self.summary.items():
            lines.append(f"  {key}: {value}")
        lines.append("")
        shown = self.findings[:limit]
        if not shown:
            lines.append("No findings.")
            return "\n".join(lines) + "\n"
        lines.append(f"Findings (showing {len(shown)} of {len(self.findings)})")
        for item in shown:
            lines.append(
                f"  [{item.category}] id={item.token_id} token={item.display!r} "
                f"freq={item.frequency} substr={item.substring_count} :: {item.detail}"
            )
        if len(self.findings) > limit:
            lines.append(f"  ... {len(self.findings) - limit} more findings omitted")
        return "\n".join(lines) + "\n"


def _is_valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _count_substrings(haystack: bytes, needle: bytes) -> int:
    if not needle:
        return 0
    count = 0
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        count += 1
        start = idx + 1
    return count


def _corpus_bytes(texts: Sequence[str]) -> bytes:
    return b"\n".join(text.encode("utf-8") for text in texts)


def token_frequencies(tokenizer: BPETokenizer, texts: Sequence[str]) -> tuple[Counter[int], int]:
    counts: Counter[int] = Counter()
    total = 0
    for text in texts:
        ids = tokenizer.encode(text)
        counts.update(ids)
        total += len(ids)
    return counts, total


def detect_undertrained(
    tokenizer: BPETokenizer,
    texts: Sequence[str] | str,
    *,
    rare_threshold: int = 2,
    severe_threshold: int = 1,
    substring_min: int = 3,
    include_bytes: bool = False,
    max_findings: int | None = None,
) -> DetectionReport:
    """Detect unused, rare, unreachable, and merge-shadowed tokens.

    Categories
    ----------
    unused:
        Token id never produced when encoding the reference corpus.
    rare:
        Token id appears, but at or below ``rare_threshold``.
    unreachable:
        Merge token whose byte expansion never occurs in the corpus, or whose
        parent tokens are both unused while the child is also unused.
    byte_fragment:
        Non-special token whose bytes are not valid UTF-8 *and* whose id is
        unused or rare on this corpus.
    merge_shadowed:
        Token byte sequence occurs at least ``substring_min`` times, but the
        tokenizer emits the id at most ``severe_threshold`` times. This is the
        classic undertrained / glitch-token signature: the string exists, the
        embedding is barely trained.
    """
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        raise ValueError("at least one reference text is required")
    if rare_threshold < 0 or severe_threshold < 0 or substring_min < 1:
        raise ValueError("thresholds must be non-negative and substring_min >= 1")

    freq, corpus_tokens = token_frequencies(tokenizer, texts)
    blob = _corpus_bytes(texts)

    findings: list[TokenFinding] = []
    unused = rare = unreachable = fragments = shadowed = 0

    start_id = 0 if include_bytes else BYTE_VOCAB_SIZE
    for token_id in range(start_id, tokenizer.vocab_size):
        frequency = int(freq.get(token_id, 0))
        raw = tokenizer.token_bytes(token_id)
        display = tokenizer.token_display(token_id)
        parents = tokenizer.merge_parents(token_id)
        parent_freqs = (
            [int(freq.get(parents[0], 0)), int(freq.get(parents[1], 0))] if parents else None
        )

        is_special = token_id in tokenizer.id_to_special
        substr = 0 if is_special else _count_substrings(blob, raw)

        categories: list[tuple[str, str]] = []

        if frequency == 0:
            unused += 1
            categories.append(("unused", "token id never emitted on the reference corpus"))

        if 0 < frequency <= rare_threshold:
            rare += 1
            categories.append(
                (
                    "rare",
                    f"token frequency {frequency} is at or below rare_threshold={rare_threshold}",
                )
            )

        if parents is not None:
            left_f, right_f = parent_freqs or [0, 0]
            bytes_missing = substr == 0
            orphan_parents = frequency == 0 and left_f == 0 and right_f == 0
            if bytes_missing or orphan_parents:
                unreachable += 1
                if bytes_missing:
                    detail = "merge expansion bytes never occur in the reference corpus"
                else:
                    detail = "merge token and both parents are unused (orphan merge)"
                categories.append(("unreachable", detail))

            if not is_special and substr >= substring_min and frequency <= severe_threshold:
                shadowed += 1
                categories.append(
                    (
                        "merge_shadowed",
                        (
                            f"byte sequence occurs {substr} times but id is emitted "
                            f"{frequency} times (possible glitch / undertrained token)"
                        ),
                    )
                )

        if (
            not is_special
            and token_id >= BYTE_VOCAB_SIZE
            and not _is_valid_utf8(raw)
            and frequency <= rare_threshold
        ):
            fragments += 1
            categories.append(
                (
                    "byte_fragment",
                    "token bytes are not valid UTF-8 and the id is unused or rare",
                )
            )

        # Keep the highest-severity category as the primary label, but emit one
        # finding per matched category so reports stay auditable.
        for category, detail in categories:
            findings.append(
                TokenFinding(
                    token_id=token_id,
                    display=display,
                    hex=raw.hex(),
                    category=category,
                    frequency=frequency,
                    substring_count=substr,
                    detail=detail,
                    parents=list(parents) if parents else None,
                    parent_frequencies=parent_freqs,
                )
            )

    severity = {
        "merge_shadowed": 0,
        "unreachable": 1,
        "unused": 2,
        "byte_fragment": 3,
        "rare": 4,
    }
    findings.sort(key=lambda item: (severity.get(item.category, 9), item.frequency, item.token_id))
    if max_findings is not None:
        findings = findings[:max_findings]

    used = sum(1 for token_id in range(tokenizer.vocab_size) if freq.get(token_id, 0) > 0)
    summary = {
        "used_tokens": used,
        "unused_fraction": round(unused / max(tokenizer.vocab_size - start_id, 1), 4),
        "recommendation": _recommendation(unused, shadowed, unreachable, tokenizer.vocab_size),
    }
    return DetectionReport(
        vocab_size=tokenizer.vocab_size,
        corpus_tokens=corpus_tokens,
        unused_count=unused,
        rare_count=rare,
        unreachable_count=unreachable,
        byte_fragment_count=fragments,
        merge_shadowed_count=shadowed,
        findings=findings,
        summary=summary,
        thresholds={
            "rare_threshold": rare_threshold,
            "severe_threshold": severe_threshold,
            "substring_min": substring_min,
            "include_bytes": include_bytes,
        },
    )


def _recommendation(unused: int, shadowed: int, unreachable: int, vocab_size: int) -> str:
    if unused == 0 and shadowed == 0 and unreachable == 0:
        return "No unused, unreachable, or merge-shadowed tokens on this corpus."
    parts: list[str] = []
    if unused:
        parts.append(
            f"{unused} unused ids ({unused / vocab_size:.1%} of vocab) — consider more data, "
            "a smaller vocab, or continued pretraining before relying on these embeddings"
        )
    if shadowed:
        parts.append(
            f"{shadowed} merge-shadowed tokens appear as text but rarely as ids — "
            "inspect them as glitch-token candidates"
        )
    if unreachable:
        parts.append(
            f"{unreachable} unreachable/orphan merges never fire on this corpus — "
            "they are dead capacity for the evaluated domain"
        )
    return "; ".join(parts)


def frequencies_from_mapping(raw: Mapping[str, int] | Mapping[int, int]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for key, value in raw.items():
        counts[int(key)] += int(value)
    return counts
