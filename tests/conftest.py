"""Shared fixtures for token-lab tests."""

from __future__ import annotations

import pytest

from token_lab.bpe import train_bpe
from token_lab.corpora import combined_training_text, load_bundled_corpora


@pytest.fixture(scope="session")
def bundled_corpora() -> dict[str, str]:
    return load_bundled_corpora()


@pytest.fixture(scope="session")
def trained_tokenizer():
    text = combined_training_text()
    return train_bpe([text], vocab_size=400, pattern="gpt2", min_frequency=2)
