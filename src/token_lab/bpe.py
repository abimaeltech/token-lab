"""From-scratch byte-level BPE tokenizer with regex pre-tokenization."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from re import Pattern
from typing import Any

from token_lab.patterns import GPT2_PATTERN, compile_pattern, pretokenize, resolve_pattern

BYTE_VOCAB_SIZE = 256
DEFAULT_SPECIAL_TOKENS = ("<|endoftext|>", "<|pad|>")
ARTIFACT_FORMAT = "token-lab-v1"


def _pair_counts_for_word(ids: Sequence[int]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for i in range(len(ids) - 1):
        counts[(ids[i], ids[i + 1])] += 1
    return counts


def _merge_ids(ids: Sequence[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace non-overlapping left-to-right occurrences of *pair* with *new_id*."""
    if len(ids) < 2:
        return list(ids)
    merged: list[int] = []
    i = 0
    a, b = pair
    last = len(ids) - 1
    while i < len(ids):
        if i < last and ids[i] == a and ids[i + 1] == b:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


def _best_pair(pair_freq: Mapping[tuple[int, int], int]) -> tuple[int, int] | None:
    if not pair_freq:
        return None
    # Highest frequency, then lexicographically smallest pair for determinism.
    return min(pair_freq.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))[0]


@dataclass
class TokenizerArtifact:
    """Serializable tokenizer state."""

    merges: list[tuple[int, int]]
    special_tokens: list[str]
    pattern: str | None
    pattern_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    format: str = ARTIFACT_FORMAT

    def to_dict(self) -> dict[str, Any]:
        vocab = _build_vocab_listing(self.merges, self.special_tokens)
        return {
            "format": self.format,
            "pattern": self.pattern,
            "pattern_name": self.pattern_name,
            "special_tokens": list(self.special_tokens),
            "merges": [[a, b] for a, b in self.merges],
            "vocab": vocab,
            "vocab_size": len(vocab),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenizerArtifact:
        fmt = data.get("format", ARTIFACT_FORMAT)
        if fmt != ARTIFACT_FORMAT:
            raise ValueError(f"Unsupported tokenizer format: {fmt!r}")
        merges_raw = data.get("merges")
        if not isinstance(merges_raw, list):
            raise ValueError("Tokenizer artifact is missing a merges list")
        merges: list[tuple[int, int]] = []
        for item in merges_raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"Invalid merge entry: {item!r}")
            merges.append((int(item[0]), int(item[1])))
        special = data.get("special_tokens") or []
        if not isinstance(special, list) or not all(isinstance(s, str) for s in special):
            raise ValueError("special_tokens must be a list of strings")
        pattern = data.get("pattern")
        if pattern is not None and not isinstance(pattern, str):
            raise ValueError("pattern must be a string or null")
        metadata = data.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        return cls(
            merges=merges,
            special_tokens=list(special),
            pattern=pattern,
            pattern_name=data.get("pattern_name"),
            metadata=dict(metadata),
            format=fmt,
        )


def _merge_base_id(special_tokens: Sequence[str]) -> int:
    return BYTE_VOCAB_SIZE + len(special_tokens)


def _build_id_to_bytes(
    merges: Sequence[tuple[int, int]], special_tokens: Sequence[str]
) -> dict[int, bytes]:
    id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(BYTE_VOCAB_SIZE)}
    next_id = _merge_base_id(special_tokens)
    for a, b in merges:
        if a not in id_to_bytes or b not in id_to_bytes:
            raise ValueError(f"Merge ({a}, {b}) references unknown token ids")
        id_to_bytes[next_id] = id_to_bytes[a] + id_to_bytes[b]
        next_id += 1
    return id_to_bytes


def _build_vocab_listing(
    merges: Sequence[tuple[int, int]], special_tokens: Sequence[str]
) -> list[dict[str, Any]]:
    id_to_bytes = _build_id_to_bytes(merges, special_tokens)
    listing: list[dict[str, Any]] = []
    for token_id in range(BYTE_VOCAB_SIZE):
        raw = id_to_bytes[token_id]
        listing.append(
            {
                "id": token_id,
                "kind": "byte",
                "hex": raw.hex(),
                "bytes": list(raw),
            }
        )
    for offset, token in enumerate(special_tokens):
        listing.append(
            {
                "id": BYTE_VOCAB_SIZE + offset,
                "kind": "special",
                "text": token,
                "hex": token.encode("utf-8").hex(),
            }
        )
    merge_base = _merge_base_id(special_tokens)
    for index, (a, b) in enumerate(merges):
        token_id = merge_base + index
        raw = id_to_bytes[token_id]
        listing.append(
            {
                "id": token_id,
                "kind": "merge",
                "hex": raw.hex(),
                "parents": [a, b],
                "bytes": list(raw),
            }
        )
    return listing


class BPETokenizer:
    """Byte-level BPE tokenizer with optional regex pre-tokenization."""

    def __init__(
        self,
        merges: Sequence[tuple[int, int]] | None = None,
        special_tokens: Sequence[str] | None = None,
        pattern: str | None = "gpt2",
        metadata: Mapping[str, Any] | None = None,
        pattern_name: str | None = None,
    ) -> None:
        self.special_tokens = list(special_tokens or [])
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special_tokens must be unique")
        if any(not tok for tok in self.special_tokens):
            raise ValueError("special tokens must be non-empty strings")

        self.pattern_name = (
            pattern_name
            if pattern_name is not None
            else (pattern if pattern in {"gpt2", "cl100k", "whitespace", "none"} else None)
        )
        resolved = resolve_pattern(pattern)
        self.pattern = resolved
        self._compiled: Pattern[str] | None = compile_pattern(pattern)
        self.merges = [tuple(pair) for pair in (merges or [])]
        self.metadata = dict(metadata or {})

        self.special_to_id = {tok: BYTE_VOCAB_SIZE + i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special = {idx: tok for tok, idx in self.special_to_id.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.merge_base = _merge_base_id(self.special_tokens)
        self.merge_to_id = {pair: self.merge_base + rank for rank, pair in enumerate(self.merges)}
        self.id_to_bytes = _build_id_to_bytes(self.merges, self.special_tokens)
        self.vocab_size = self.merge_base + len(self.merges)
        self._special_split = self._compile_special_splitter()

    def _compile_special_splitter(self) -> Pattern[str] | None:
        if not self.special_tokens:
            return None
        ordered = sorted(self.special_tokens, key=len, reverse=True)
        escaped = "|".join(re.escape(tok) for tok in ordered)
        return re.compile(f"({escaped})")

    @property
    def n_merges(self) -> int:
        return len(self.merges)

    def token_bytes(self, token_id: int) -> bytes:
        if token_id in self.id_to_special:
            return self.id_to_special[token_id].encode("utf-8")
        try:
            return self.id_to_bytes[token_id]
        except KeyError as exc:
            raise KeyError(f"Unknown token id: {token_id}") from exc

    def token_display(self, token_id: int) -> str:
        if token_id in self.id_to_special:
            return self.id_to_special[token_id]
        raw = self.token_bytes(token_id)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"<{raw.hex()}>"
        if text.isprintable() and text not in {"\n", "\t", "\r"}:
            return text
        return f"<{raw.hex()}>"

    def _encode_bytes(self, data: bytes) -> list[int]:
        if not data:
            return []
        ids = list(data)
        if not self.merge_ranks:
            return ids
        while len(ids) >= 2:
            best_rank: int | None = None
            best_index: int | None = None
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is None:
                    continue
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_index = i
                    best_pair = pair
            if best_index is None or best_pair is None:
                break
            new_id = self.merge_to_id[best_pair]
            ids = [*ids[:best_index], new_id, *ids[best_index + 2 :]]
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in pretokenize(text, self._compiled):
            ids.extend(self._encode_bytes(piece.encode("utf-8")))
        return ids

    def encode(
        self,
        text: str,
        *,
        allowed_special: bool | Iterable[str] = True,
        disallowed_special: Iterable[str] | None = None,
    ) -> list[int]:
        """Encode *text* to token ids. Special tokens are recognized by default."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        allowed = self._normalize_allowed_special(allowed_special, disallowed_special)
        if not allowed or self._special_split is None:
            self._reject_disallowed_specials(text, allowed)
            return self._encode_ordinary(text)

        ids: list[int] = []
        for part in self._special_split.split(text):
            if not part:
                continue
            if part in allowed:
                ids.append(self.special_to_id[part])
            else:
                if part in self.special_to_id:
                    raise ValueError(f"Disallowed special token in text: {part!r}")
                ids.extend(self._encode_ordinary(part))
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        allowed_special: bool | Iterable[str] = True,
    ) -> list[list[int]]:
        return [self.encode(text, allowed_special=allowed_special) for text in texts]

    def decode(self, ids: Sequence[int], *, errors: str = "strict") -> str:
        """Decode token ids back to text. Byte pieces are joined before UTF-8 decoding."""
        if errors not in {"strict", "replace", "ignore"}:
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        pieces: list[str] = []
        buf = bytearray()

        def flush() -> None:
            nonlocal buf
            if buf:
                pieces.append(bytes(buf).decode("utf-8", errors=errors))
                buf = bytearray()

        for token_id in ids:
            token_id = int(token_id)
            if token_id in self.id_to_special:
                flush()
                pieces.append(self.id_to_special[token_id])
                continue
            raw = self.id_to_bytes.get(token_id)
            if raw is None:
                raise KeyError(f"Unknown token id: {token_id}")
            buf.extend(raw)
        flush()
        return "".join(pieces)

    def decode_batch(self, batch: Sequence[Sequence[int]], *, errors: str = "strict") -> list[str]:
        return [self.decode(ids, errors=errors) for ids in batch]

    def _normalize_allowed_special(
        self,
        allowed_special: bool | Iterable[str],
        disallowed_special: Iterable[str] | None,
    ) -> set[str]:
        if allowed_special is True:
            allowed = set(self.special_tokens)
        elif allowed_special is False:
            allowed = set()
        else:
            allowed = set(allowed_special)
            unknown = allowed - set(self.special_tokens)
            if unknown:
                raise ValueError(f"Unknown special tokens: {sorted(unknown)}")
        if disallowed_special is not None:
            allowed -= set(disallowed_special)
        return allowed

    def _reject_disallowed_specials(self, text: str, allowed: set[str]) -> None:
        for tok in self.special_tokens:
            if tok not in allowed and tok in text:
                raise ValueError(f"Disallowed special token in text: {tok!r}")

    def to_artifact(self) -> TokenizerArtifact:
        return TokenizerArtifact(
            merges=list(self.merges),
            special_tokens=list(self.special_tokens),
            pattern=self.pattern,
            pattern_name=self.pattern_name,
            metadata=dict(self.metadata),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_artifact().to_dict()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        artifact = TokenizerArtifact.from_dict(data)
        pattern = artifact.pattern_name or artifact.pattern
        return cls(
            merges=artifact.merges,
            special_tokens=artifact.special_tokens,
            pattern=pattern if artifact.pattern_name else artifact.pattern,
            metadata=artifact.metadata,
            pattern_name=artifact.pattern_name,
        )

    def merge_parents(self, token_id: int) -> tuple[int, int] | None:
        if token_id < self.merge_base:
            return None
        index = token_id - self.merge_base
        if index < 0 or index >= len(self.merges):
            return None
        return self.merges[index]

    def expand_ancestors(self, token_id: int) -> list[int]:
        """Return byte-or-special ancestor ids that compose *token_id*."""
        if token_id in self.id_to_special or token_id < BYTE_VOCAB_SIZE:
            return [token_id]
        parents = self.merge_parents(token_id)
        if parents is None:
            raise KeyError(f"Unknown token id: {token_id}")
        left, right = parents
        return self.expand_ancestors(left) + self.expand_ancestors(right)


def train_bpe(
    texts: Iterable[str],
    vocab_size: int = 512,
    *,
    pattern: str | None = "gpt2",
    special_tokens: Sequence[str] | None = None,
    min_frequency: int = 2,
    metadata: Mapping[str, Any] | None = None,
    verbose: bool = False,
) -> BPETokenizer:
    """Train a byte-level BPE tokenizer on an iterable of strings.

    Pair statistics are maintained incrementally: only pretokens that contain
    the winning pair are rewritten after each merge.
    """
    if vocab_size < BYTE_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be >= {BYTE_VOCAB_SIZE}")
    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")

    specials = list(DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens)
    if len(set(specials)) != len(specials):
        raise ValueError("special_tokens must be unique")

    min_vocab = BYTE_VOCAB_SIZE + len(specials)
    if vocab_size < min_vocab:
        raise ValueError(f"vocab_size must be >= {min_vocab} to fit bytes and special tokens")

    compiled = compile_pattern(pattern)
    resolved = resolve_pattern(pattern)
    pattern_name = pattern if pattern in {"gpt2", "cl100k", "whitespace", "none"} else None

    word_freq: Counter[tuple[int, ...]] = Counter()
    n_chars = 0
    n_bytes = 0
    n_docs = 0
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("training texts must be strings")
        n_docs += 1
        n_chars += len(text)
        n_bytes += len(text.encode("utf-8"))
        ordinary = _strip_specials_for_training(text, specials)
        for piece in pretokenize(ordinary, compiled):
            raw = piece.encode("utf-8")
            if raw:
                word_freq[tuple(raw)] += 1

    words: dict[int, list[int]] = {}
    freqs: dict[int, int] = {}
    for idx, (token_tuple, freq) in enumerate(word_freq.items()):
        words[idx] = list(token_tuple)
        freqs[idx] = freq

    pair_freq: dict[tuple[int, int], int] = defaultdict(int)
    pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
    for idx, ids in words.items():
        freq = freqs[idx]
        for pair, count in _pair_counts_for_word(ids).items():
            pair_freq[pair] += count * freq
            pair_words[pair].add(idx)

    merges: list[tuple[int, int]] = []
    next_id = BYTE_VOCAB_SIZE + len(specials)
    target_merges = vocab_size - next_id

    while len(merges) < target_merges:
        pair = _best_pair({p: c for p, c in pair_freq.items() if c >= min_frequency})
        if pair is None:
            break
        affected = list(pair_words.get(pair, ()))
        if not affected:
            pair_freq.pop(pair, None)
            continue

        new_id = next_id
        next_id += 1
        merges.append(pair)

        for idx in affected:
            old_ids = words[idx]
            freq = freqs[idx]
            old_counts = _pair_counts_for_word(old_ids)
            new_ids = _merge_ids(old_ids, pair, new_id)
            if new_ids == old_ids:
                continue
            words[idx] = new_ids
            new_counts = _pair_counts_for_word(new_ids)

            for old_pair, count in old_counts.items():
                pair_freq[old_pair] -= count * freq
                if pair_freq[old_pair] <= 0:
                    pair_freq.pop(old_pair, None)
                holders = pair_words.get(old_pair)
                if holders is not None:
                    holders.discard(idx)
                    if not holders:
                        pair_words.pop(old_pair, None)

            for new_pair, count in new_counts.items():
                pair_freq[new_pair] += count * freq
                pair_words[new_pair].add(idx)

        if verbose and (len(merges) % 50 == 0 or len(merges) == target_merges):
            print(f"merge {len(merges)}/{target_merges}: {pair} -> {new_id}")

    meta = {
        "trainer": "token-lab-bpe",
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "n_docs": n_docs,
        "n_chars": n_chars,
        "n_bytes": n_bytes,
        "n_pretokens": int(sum(word_freq.values())),
        "n_unique_pretokens": len(word_freq),
        "n_merges": len(merges),
    }
    if metadata:
        meta.update(dict(metadata))

    return BPETokenizer(
        merges=merges,
        special_tokens=specials,
        pattern=pattern_name or resolved,
        metadata=meta,
        pattern_name=pattern_name,
    )


def _strip_specials_for_training(text: str, specials: Sequence[str]) -> str:
    if not specials:
        return text
    for tok in sorted(specials, key=len, reverse=True):
        if tok in text:
            text = text.replace(tok, " ")
    return text


def load_corpus_texts(paths: Sequence[str | Path]) -> list[str]:
    texts: list[str] = []
    for path in paths:
        texts.append(Path(path).read_text(encoding="utf-8"))
    return texts


# Re-export default pattern for callers that import from this module.
DEFAULT_PATTERN = GPT2_PATTERN
