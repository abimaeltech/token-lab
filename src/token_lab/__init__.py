"""token-lab: byte-level BPE training, multilingual analysis, and diagnostics."""

from token_lab.analyzer import AnalysisReport, LanguageMetrics, analyze_corpora, analyze_text
from token_lab.bpe import BPETokenizer, TokenizerArtifact, train_bpe
from token_lab.detector import DetectionReport, detect_undertrained
from token_lab.patterns import CL100K_PATTERN, GPT2_PATTERN, PATTERN_PRESETS

__all__ = [
    "CL100K_PATTERN",
    "GPT2_PATTERN",
    "PATTERN_PRESETS",
    "AnalysisReport",
    "BPETokenizer",
    "DetectionReport",
    "LanguageMetrics",
    "TokenizerArtifact",
    "analyze_corpora",
    "analyze_text",
    "detect_undertrained",
    "train_bpe",
]

__version__ = "0.1.0"
