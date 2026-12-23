"""scripts/compare_boundary_rules.py のテスト(モデルは使わない)。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_boundary_rules import (  # noqa: E402
    ChunkResult,
    RawSegment,
    Word,
    assign,
    conditions_key,
    input_key,
    parse_args,
)
from loopscribe.chunker import ChunkSpan  # noqa: E402


def test_default_rules_follow_app() -> None:
    args = parse_args(["a.wav", "--out-dir", "out"])
    assert args.word_timestamps
    assert args.rules == ["word", "start", "mid", "fill"]

    args = parse_args(["a.wav", "--out-dir", "out", "--no-word-timestamps"])
    assert args.rules == ["start", "mid", "fill"]

    with pytest.raises(SystemExit):
        parse_args(["a.wav", "--out-dir", "out", "--no-word-timestamps", "--rules", "word"])


def test_word_rule_keeps_segment_without_words() -> None:
    segments = [
        RawSegment(1.0, 2.0, "語なし", words=[]),
        RawSegment(3.0, 4.0, "語あり", words=[Word(3.0, 4.0, "語あり")]),
    ]
    results = [ChunkResult(ChunkSpan(0, 0.0, 30.0), 0.0, segments)]

    kept = assign(results, "word", chunk_seconds=30.0, overlap_seconds=3.0)

    assert [s.text for s in kept] == ["語なし", "語あり"]


def test_input_key_differs_by_name_and_content(tmp_path: Path) -> None:
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"1")
    b.write_bytes(b"1")
    first = input_key(a)
    assert first != input_key(b)

    a.write_bytes(b"2")
    assert input_key(a) != first


@pytest.mark.parametrize("overlaps", [["-1"], ["3", "30"], ["nan"]])
def test_invalid_overlaps_are_rejected(overlaps: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["a.wav", "--out-dir", "out", "--overlaps", *overlaps])


def test_conditions_key_follows_inference_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    before = conditions_key()
    monkeypatch.setattr("compare_boundary_rules.BEAM_SIZE", 5)

    assert conditions_key() != before
