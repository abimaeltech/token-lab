# token-lab

Byte-level BPE tokenizer training, multilingual fertility analysis, and undertrained-token diagnostics for the AbimaelTech AI Training Suite.

`token-lab` trains a real CPU Byte Pair Encoding tokenizer from UTF-8 bytes, round-trips any Unicode string (Portuguese accents, emoji, source code), and then measures how expensive that tokenizer is across English, Portuguese, and code. A second diagnostic pass flags unused, rare, unreachable, and merge-shadowed tokens before those rows become glitch embeddings.

## Architecture

```mermaid
flowchart LR
    corpora[Multilingual and code corpora] --> train[train BPE]
    train --> artifact[tokenizer.json]
    artifact --> encode[encode / decode]
    encode --> analyze[analyze fertility and compression]
    encode --> detect[detect undertrained tokens]
    analyze --> reports[JSON / Markdown / terminal reports]
    detect --> reports
```

Training writes a JSON artifact (`vocab`, `merges`, special tokens, regex pattern, metadata). The same artifact is loaded for encode/decode, multilingual analysis, and undertrained-token detection.

## Features

- From-scratch byte-level BPE trainer with incremental pair-count updates
- GPT-2-style and cl100k-style regex pre-tokenization, plus custom patterns
- Special tokens such as `<|endoftext|>` and `<|pad|>`
- Lossless `encode()` / `decode()` and batch helpers
- JSON save/load with reconstructable vocabulary listings
- Fertility, compression (bytes/token and chars/token), split rate, token tax vs English, vocabulary utilization, and token-length histograms
- Undertrained-token detector: unused, rare/tail, unreachable/orphan merges, UTF-8 byte fragments, and merge-shadowed glitch candidates
- `token-lab` CLI: `train`, `encode`, `decode`, `analyze`, `detect`, `bench`

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python 3.11+. Runtime dependencies are stdlib-only.

## CLI

```bash
# Train on the bundled English, Portuguese, and code samples
token-lab train --vocab-size 512 -o tokenizer.json

# Round-trip Unicode text
token-lab encode -t tokenizer.json --text "Olá, mundo! def hello(): return 'ok' 🚀"
token-lab decode -t tokenizer.json --ids 79 108 399 44

# Fertility / compression, including Portuguese and code
token-lab analyze -t tokenizer.json --baseline english

# Undertrained / glitch-token diagnostics
token-lab detect -t tokenizer.json

# Real CPU benchmark on the bundled corpora
token-lab bench --vocab-size 512
```

User corpora can be passed as repeated `--corpus path` or `--corpus name=path` flags.

## Python API

```python
from token_lab import analyze_corpora, detect_undertrained, train_bpe
from token_lab.corpora import combined_training_text, load_bundled_corpora

tokenizer = train_bpe([combined_training_text()], vocab_size=512)
text = "Não se esqueça: coração, avaliação e 🚀"
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text

report = analyze_corpora(tokenizer, load_bundled_corpora(), baseline="english")
print(report.to_terminal())

findings = detect_undertrained(tokenizer, list(load_bundled_corpora().values()))
print(findings.to_terminal())
```

See `examples/python_api.py` for a runnable script.

## Measured CPU results

Numbers below were measured in this repository on the bundled English, Portuguese, and source-code samples. The tokenizer was trained with `vocab_size=512` and the GPT-2-style pre-tokenizer. These demonstration corpora are small, so fertility is higher than a production 32k–128k vocabulary.

### Benchmark (`token-lab bench --vocab-size 512 --repeats 3`)

| Metric | Value |
|---|---:|
| Train time | 0.119 s |
| Encode time (combined corpus) | 0.0145 s |
| Decode time | 0.00084 s |
| Combined chars / bytes / tokens | 6359 / 6442 / 2953 |
| Encode throughput | 437,444 chars/s · 203,141 tokens/s |
| Decode throughput | 3,510,941 tokens/s |

### Fertility and compression (`token-lab analyze`)

| Language | Words | Tokens | Fertility | Bytes/token | Chars/token | Split rate | Token tax vs English | Vocab util. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English | 335 | 1015 | 3.030 | 2.205 | 2.205 | 89.3% | 1.000 | 41.6% |
| Portuguese | 366 | 1152 | 3.148 | 2.174 | 2.102 | 78.1% | 1.039 | 42.0% |
| Code | 188 | 784 | 4.170 | 2.162 | 2.162 | 78.2% | 1.376 | 35.4% |

Portuguese pays a small fertility tax versus English on this mixture (1.039). Source code pays a larger tax (1.376) because identifiers, punctuation, and indentation split into more pieces at vocab size 512.

### Undertrained-token scan (`token-lab detect`)

On the same 512-id tokenizer and bundled corpora: 16 unused ids, 19 rare/tail ids, 0 unreachable merges, 2 rare UTF-8 byte fragments, and 21 merge-shadowed candidates whose strings occur in the corpus more often than the encoder emits the corresponding id.

## Project structure

```
src/token_lab/
  bpe.py          byte-level BPE trainer, encoder, decoder, JSON artifacts
  patterns.py     GPT-2 / cl100k / whitespace pre-tokenization
  analyzer.py     fertility, compression, token tax, length histograms
  detector.py     unused, rare, unreachable, and merge-shadowed tokens
  bench.py        CPU train / encode / decode benchmark
  cli.py          token-lab console script
  corpora.py      bundled English, Portuguese, and code samples
  data/           UTF-8 sample corpora
tests/            unit, integration, and CLI tests
examples/         Python API walkthrough
```

## License

MIT. See [LICENSE](LICENSE).
