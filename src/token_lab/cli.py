"""Command-line interface for token-lab."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from token_lab import __version__
from token_lab.analyzer import AnalysisReport, analyze_corpora, load_named_corpora
from token_lab.bench import run_benchmark
from token_lab.bpe import DEFAULT_SPECIAL_TOKENS, BPETokenizer, load_corpus_texts, train_bpe
from token_lab.corpora import BUNDLED_NAMES, load_bundled_corpora
from token_lab.detector import detect_undertrained


def _add_tokenizer_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-t",
        "--tokenizer",
        required=True,
        help="Path to a tokenizer JSON artifact",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="token-lab",
        description=(
            "Train byte-level BPE tokenizers, analyze multilingual fertility, "
            "and detect undertrained tokens."
        ),
    )
    parser.add_argument("--version", action="version", version=f"token-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train a byte-level BPE tokenizer")
    train.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Training corpus path (repeatable). Defaults to bundled samples.",
    )
    train.add_argument("--vocab-size", type=int, default=512)
    train.add_argument(
        "--pattern",
        default="gpt2",
        help="Preset name (gpt2, cl100k, whitespace, none) or a raw regex",
    )
    train.add_argument(
        "--special-token",
        action="append",
        default=None,
        help="Special token (repeatable). Defaults to <|endoftext|> and <|pad|>.",
    )
    train.add_argument("--min-frequency", type=int, default=2)
    train.add_argument("-o", "--output", required=True, help="Output JSON path")
    train.add_argument("--verbose", action="store_true")

    encode = sub.add_parser("encode", help="Encode text to token ids")
    _add_tokenizer_arg(encode)
    encode.add_argument("--text", help="Literal text to encode")
    encode.add_argument("--file", help="UTF-8 file to encode")
    encode.add_argument(
        "--no-special",
        action="store_true",
        help="Treat special-token strings as ordinary text",
    )
    encode.add_argument("--json", action="store_true", help="Emit a JSON array of ids")

    decode = sub.add_parser("decode", help="Decode token ids to text")
    _add_tokenizer_arg(decode)
    decode.add_argument("--ids", nargs="+", type=int, help="Token ids")
    decode.add_argument("--file", help="File containing whitespace-separated ids or a JSON array")
    decode.add_argument(
        "--errors",
        default="strict",
        choices=("strict", "replace", "ignore"),
    )

    analyze = sub.add_parser("analyze", help="Measure fertility and compression")
    _add_tokenizer_arg(analyze)
    analyze.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Corpus as path or name=path (repeatable). Defaults to bundled samples.",
    )
    analyze.add_argument("--baseline", default="english")
    analyze.add_argument("--json-out", help="Write the JSON report to this path")
    analyze.add_argument("--markdown-out", help="Write the Markdown report to this path")
    analyze.add_argument(
        "--format",
        choices=("terminal", "markdown", "json"),
        default="terminal",
    )

    detect = sub.add_parser("detect", help="Detect undertrained or unused tokens")
    _add_tokenizer_arg(detect)
    detect.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Reference corpus path (repeatable). Defaults to bundled samples.",
    )
    detect.add_argument("--rare-threshold", type=int, default=2)
    detect.add_argument("--severe-threshold", type=int, default=1)
    detect.add_argument("--substring-min", type=int, default=3)
    detect.add_argument("--include-bytes", action="store_true")
    detect.add_argument("--json-out", help="Write the JSON report to this path")
    detect.add_argument("--markdown-out", help="Write the Markdown report to this path")
    detect.add_argument(
        "--format",
        choices=("terminal", "markdown", "json"),
        default="terminal",
    )

    bench = sub.add_parser("bench", help="Run a real CPU train/encode/decode benchmark")
    bench.add_argument("--vocab-size", type=int, default=512)
    bench.add_argument("--pattern", default="gpt2")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--json-out", help="Write benchmark JSON to this path")

    return parser


def _read_text_arg(text: str | None, file: str | None) -> str:
    if text is not None and file is not None:
        raise SystemExit("pass only one of --text or --file")
    if text is not None:
        return text
    if file is not None:
        return Path(file).read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("provide --text, --file, or stdin")


def _parse_ids(ids: list[int] | None, file: str | None) -> list[int]:
    if ids and file:
        raise SystemExit("pass only one of --ids or --file")
    if ids:
        return ids
    raw = Path(file).read_text(encoding="utf-8") if file else sys.stdin.read()
    raw = raw.strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise SystemExit("JSON ids payload must be an array")
        return [int(x) for x in data]
    return [int(part) for part in raw.replace(",", " ").split()]


def _load_corpora_or_bundled(specs: list[str]) -> dict[str, str]:
    if specs:
        return load_named_corpora(specs)
    return load_bundled_corpora()


def _emit_report(report: AnalysisReport | object, fmt: str) -> None:
    if fmt == "json":
        sys.stdout.write(report.to_json())  # type: ignore[attr-defined]
    elif fmt == "markdown":
        sys.stdout.write(report.to_markdown())  # type: ignore[attr-defined]
    else:
        sys.stdout.write(report.to_terminal())  # type: ignore[attr-defined]


def cmd_train(args: argparse.Namespace) -> int:
    paths = args.corpus
    texts = load_corpus_texts(paths) if paths else list(load_bundled_corpora().values())
    specials = (
        args.special_token if args.special_token is not None else list(DEFAULT_SPECIAL_TOKENS)
    )
    tokenizer = train_bpe(
        texts,
        vocab_size=args.vocab_size,
        pattern=args.pattern,
        special_tokens=specials,
        min_frequency=args.min_frequency,
        verbose=args.verbose,
        metadata={"cli": "token-lab train", "corpora": paths or list(BUNDLED_NAMES)},
    )
    tokenizer.save(args.output)
    print(
        f"saved {args.output} vocab_size={tokenizer.vocab_size} "
        f"merges={tokenizer.n_merges} pattern={tokenizer.pattern_name or tokenizer.pattern}"
    )
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.tokenizer)
    text = _read_text_arg(args.text, args.file)
    ids = tokenizer.encode(text, allowed_special=not args.no_special)
    if args.json:
        print(json.dumps(ids))
    else:
        print(" ".join(str(i) for i in ids))
    return 0


def cmd_decode(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.tokenizer)
    ids = _parse_ids(args.ids, args.file)
    sys.stdout.write(tokenizer.decode(ids, errors=args.errors))
    if not sys.stdout.isatty():
        # Keep decode lossless for piping; add a newline only for interactive use.
        pass
    else:
        sys.stdout.write("\n")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.tokenizer)
    corpora = _load_corpora_or_bundled(args.corpus)
    report = analyze_corpora(tokenizer, corpora, baseline=args.baseline)
    if args.json_out:
        report.to_json(args.json_out)
    if args.markdown_out:
        Path(args.markdown_out).write_text(report.to_markdown(), encoding="utf-8")
    _emit_report(report, args.format)
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.tokenizer)
    texts = load_corpus_texts(args.corpus) if args.corpus else list(load_bundled_corpora().values())
    report = detect_undertrained(
        tokenizer,
        texts,
        rare_threshold=args.rare_threshold,
        severe_threshold=args.severe_threshold,
        substring_min=args.substring_min,
        include_bytes=args.include_bytes,
    )
    if args.json_out:
        report.to_json(args.json_out)
    if args.markdown_out:
        Path(args.markdown_out).write_text(report.to_markdown(), encoding="utf-8")
    _emit_report(report, args.format)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    result = run_benchmark(
        vocab_size=args.vocab_size,
        pattern=args.pattern,
        repeats=args.repeats,
    )
    if args.json_out:
        result.to_json(args.json_out)
    sys.stdout.write(result.to_terminal())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {
        "train": cmd_train,
        "encode": cmd_encode,
        "decode": cmd_decode,
        "analyze": cmd_analyze,
        "detect": cmd_detect,
        "bench": cmd_bench,
    }
    try:
        return commands[args.command](args)
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
