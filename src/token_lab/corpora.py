"""Bundled multilingual and source-code sample corpora."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

BUNDLED_NAMES = ("english", "portuguese", "code")


def bundled_path(name: str) -> Path:
    if name not in BUNDLED_NAMES:
        raise KeyError(f"Unknown bundled corpus {name!r}; expected one of {BUNDLED_NAMES}")
    resource = files("token_lab.data").joinpath(f"{name}.txt")
    return Path(str(resource))


def load_bundled(name: str) -> str:
    return bundled_path(name).read_text(encoding="utf-8")


def load_bundled_corpora() -> dict[str, str]:
    return {name: load_bundled(name) for name in BUNDLED_NAMES}


def combined_training_text() -> str:
    parts = [load_bundled(name) for name in BUNDLED_NAMES]
    return "\n\n".join(parts)
