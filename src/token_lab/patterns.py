"""Regex pre-tokenization presets used by the byte-level BPE trainer."""

from __future__ import annotations

import re
from re import Pattern

# GPT-2 style splitting using the stdlib `re` Unicode word classes.
# `\w` is Unicode-aware in Python 3; `[^\W\d_]` approximates `\p{L}`.
GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""

# cl100k / GPT-4 style splitting (stdlib approximation of the tiktoken pattern).
CL100K_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\w]?[^\W\d_]+|\d{1,3}|"""
    r""" ?[^\s\w]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# Whitespace-preserving fallback: keep runs of non-space and the spaces themselves.
WHITESPACE_PATTERN = r"""\S+|\s+"""

PATTERN_PRESETS: dict[str, str | None] = {
    "gpt2": GPT2_PATTERN,
    "cl100k": CL100K_PATTERN,
    "whitespace": WHITESPACE_PATTERN,
    "none": None,
}


def resolve_pattern(pattern: str | None) -> str | None:
    """Return a regex string from a preset name, a raw pattern, or None."""
    if pattern is None:
        return None
    if pattern in PATTERN_PRESETS:
        return PATTERN_PRESETS[pattern]
    return pattern


def compile_pattern(pattern: str | None) -> Pattern[str] | None:
    resolved = resolve_pattern(pattern)
    if resolved is None:
        return None
    return re.compile(resolved, flags=re.UNICODE)


def pretokenize(text: str, pattern: Pattern[str] | None) -> list[str]:
    """Split *text* into pretokens without dropping any characters.

    If the compiled pattern fails to cover the full string, unmatched spans
    are emitted as literal pretokens so encode/decode stays lossless.
    """
    if not text:
        return []
    if pattern is None:
        return [text]

    pieces: list[str] = []
    cursor = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start > cursor:
            pieces.append(text[cursor:start])
        piece = match.group(0)
        if piece:
            pieces.append(piece)
        cursor = end
    if cursor < len(text):
        pieces.append(text[cursor:])
    if not pieces:
        return [text]
    return pieces
