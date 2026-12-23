"""scripts/eval_boundary.py のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_boundary import parse_args, production_spans  # noqa: E402


@pytest.mark.parametrize(
    ("duration", "ends"),
    [
        (57.5, [30.0, 57.0]),  # 超過分が1秒未満なら、端数の区間は作らない
        (58.0, [30.0, 57.0, 58.0]),
    ],
)
def test_production_spans_tail_follows_pipeline(duration: float, ends: list[float]) -> None:
    spans = production_spans(
        duration, chunk_seconds=30.0, overlap_seconds=3.0, min_tail_seconds=1.0
    )
    assert [s.end for s in spans] == ends


def test_duplicate_hyp_labels_are_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["segments.json", "--hyp", "a=1.txt", "--hyp", "a=2.txt"])
    assert "重複" in capsys.readouterr().err
