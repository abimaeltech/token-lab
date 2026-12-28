"""CLI end-to-end tests for train, encode, decode, analyze, detect, and bench."""

from __future__ import annotations

import json
from pathlib import Path

from token_lab.cli import main


def test_cli_train_encode_decode_roundtrip(tmp_path: Path, bundled_corpora):
    corpus = tmp_path / "train.txt"
    corpus.write_text(
        "\n\n".join(bundled_corpora.values()) + "\nNão se esqueça dos emojis 🚀\n",
        encoding="utf-8",
    )
    artifact = tmp_path / "tok.json"
    assert main(["train", "--corpus", str(corpus), "--vocab-size", "360", "-o", str(artifact)]) == 0
    assert artifact.exists()

    sample = "Olá, token-lab! def encode(s): return s 🚀"
    sample_path = tmp_path / "sample.txt"
    sample_path.write_text(sample, encoding="utf-8")

    import sys
    from io import StringIO

    stdout = StringIO()
    old = sys.stdout
    sys.stdout = stdout
    try:
        rc = main(["encode", "-t", str(artifact), "--file", str(sample_path), "--json"])
    finally:
        sys.stdout = old
    assert rc == 0
    ids = json.loads(stdout.getvalue())
    assert isinstance(ids, list) and ids

    stdout = StringIO()
    sys.stdout = stdout
    try:
        rc = main(["decode", "-t", str(artifact), "--ids", *[str(i) for i in ids]])
    finally:
        sys.stdout = old
    assert rc == 0
    # decode may omit a trailing newline when stdout is not a tty
    assert stdout.getvalue() == sample


def test_cli_analyze_and_detect(tmp_path: Path, bundled_corpora):
    artifact = tmp_path / "tok.json"
    corpus = tmp_path / "all.txt"
    corpus.write_text("\n\n".join(bundled_corpora.values()), encoding="utf-8")
    assert main(["train", "--corpus", str(corpus), "--vocab-size", "340", "-o", str(artifact)]) == 0

    json_out = tmp_path / "analyze.json"
    md_out = tmp_path / "analyze.md"
    rc = main(
        [
            "analyze",
            "-t",
            str(artifact),
            "--corpus",
            f"english={tmp_path_write(tmp_path, 'english.txt', bundled_corpora['english'])}",
            "--corpus",
            f"portuguese={tmp_path_write(tmp_path, 'portuguese.txt', bundled_corpora['portuguese'])}",
            "--corpus",
            f"code={tmp_path_write(tmp_path, 'code.txt', bundled_corpora['code'])}",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    names = {item["name"] for item in payload["languages"]}
    assert names == {"english", "portuguese", "code"}
    assert (
        "Fertility" in md_out.read_text(encoding="utf-8")
        or "fertility" in md_out.read_text(encoding="utf-8").lower()
    )

    detect_json = tmp_path / "detect.json"
    rc = main(
        [
            "detect",
            "-t",
            str(artifact),
            "--corpus",
            str(corpus),
            "--json-out",
            str(detect_json),
        ]
    )
    assert rc == 0
    detect_payload = json.loads(detect_json.read_text(encoding="utf-8"))
    assert "unused_count" in detect_payload
    assert "findings" in detect_payload


def tmp_path_write(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_cli_bench_runs():
    import sys
    from io import StringIO

    stdout = StringIO()
    old = sys.stdout
    sys.stdout = stdout
    try:
        rc = main(["bench", "--vocab-size", "320", "--repeats", "1"])
    finally:
        sys.stdout = old
    assert rc == 0
    out = stdout.getvalue()
    assert "CPU benchmark" in out
    assert "portuguese" in out
    assert "code" in out


def test_cli_version():
    import sys
    from io import StringIO

    stdout = StringIO()
    old = sys.stdout
    sys.stdout = stdout
    try:
        try:
            main(["--version"])
        except SystemExit as exc:
            assert exc.code == 0
    finally:
        sys.stdout = old
    assert "token-lab" in stdout.getvalue()
