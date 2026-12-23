"""chunker の単体テスト。"""

from __future__ import annotations

import math

import pytest

from loopscribe.chunker import (
    ChunkSpan,
    chunk_ready_at,
    chunk_ready_samples,
    chunk_span,
    ownership_bounds,
    owns_segment,
    step_seconds,
    tail_span_after_stop,
)


def test_step_seconds() -> None:
    assert step_seconds(30.0, 3.0) == 27.0


def test_step_seconds_rejects_non_positive_step() -> None:
    with pytest.raises(ValueError):
        step_seconds(3.0, 3.0)


def test_chunk_span_full() -> None:
    assert chunk_span(0, chunk_seconds=30.0, overlap_seconds=3.0) == ChunkSpan(0, 0.0, 30.0)
    span = chunk_span(1, chunk_seconds=30.0, overlap_seconds=3.0)
    assert span.start == 27.0
    assert span.end == 57.0


def test_chunk_span_with_clipped_end() -> None:
    span = chunk_span(1, chunk_seconds=30.0, overlap_seconds=3.0, end=40.0)
    assert span.start == 27.0
    assert span.end == 40.0


def test_chunk_ready() -> None:
    assert chunk_ready_at(0, chunk_seconds=30.0, overlap_seconds=3.0) == 30.0
    assert chunk_ready_at(1, chunk_seconds=30.0, overlap_seconds=3.0) == 57.0
    assert chunk_ready_samples(0, chunk_seconds=30.0, overlap_seconds=3.0) == 480_000
    assert chunk_ready_samples(1, chunk_seconds=30.0, overlap_seconds=3.0) == 912_000


def test_chunk_ready_samples_rounds_to_sample() -> None:
    # サンプル位置に割り切れない長さは、丸めたサンプル数で判定する
    assert chunk_ready_samples(0, chunk_seconds=4.00001, overlap_seconds=1.0) == 64_000


def test_ownership_middle_of_overlap() -> None:
    # チャンク0: [0, 28.5), チャンク1(非最終): [28.5, 55.5)
    b0 = ownership_bounds(0, is_last=False, chunk_seconds=30.0, overlap_seconds=3.0)
    assert b0.lo == 0.0
    assert b0.hi == 28.5
    b1 = ownership_bounds(1, is_last=False, chunk_seconds=30.0, overlap_seconds=3.0)
    assert b1.lo == 28.5
    assert b1.hi == 55.5


def test_ownership_last_has_infinite_hi() -> None:
    b = ownership_bounds(1, is_last=True, chunk_seconds=30.0, overlap_seconds=3.0)
    assert b.lo == 28.5
    assert math.isinf(b.hi)


def test_owns_segment_no_overlap_or_gap() -> None:
    # 境界 28.5 は後続チャンクが担当(半開区間)
    assert owns_segment(28.499, 0, is_last=False, chunk_seconds=30.0, overlap_seconds=3.0)
    assert not owns_segment(28.5, 0, is_last=False, chunk_seconds=30.0, overlap_seconds=3.0)
    assert owns_segment(28.5, 1, is_last=False, chunk_seconds=30.0, overlap_seconds=3.0)


def test_tail_span_when_long_enough() -> None:
    # チャンク0処理後、録音40秒 → 端数 [27, 40]
    tail = tail_span_after_stop(
        40.0,
        1,
        chunk_seconds=30.0,
        overlap_seconds=3.0,
        min_tail_seconds=1.0,
    )
    assert tail is not None
    assert tail.index == 1
    assert tail.start == 27.0
    assert tail.end == 40.0


@pytest.mark.parametrize(
    ("recorded", "next_index"),
    [
        (30.0, 1),  # チャンク0の終端ちょうど。重なりの3秒はカバー済み
        (30.9, 1),
        (57.0, 2),
        (57.9, 2),
        (0.9, 0),
    ],
)
def test_tail_span_skipped_when_shorter_than_min(recorded: float, next_index: int) -> None:
    assert (
        tail_span_after_stop(
            recorded,
            next_index,
            chunk_seconds=30.0,
            overlap_seconds=3.0,
            min_tail_seconds=1.0,
        )
        is None
    )


@pytest.mark.parametrize(
    ("recorded", "next_index", "start"),
    [
        (31.0, 1, 27.0),  # チャンク0の終端を1秒超えた
        (58.0, 2, 54.0),
        (1.0, 0, 0.0),  # 前のチャンクが無ければ、録音全体の長さで判定する
    ],
)
def test_tail_span_at_min_length(recorded: float, next_index: int, start: float) -> None:
    tail = tail_span_after_stop(
        recorded,
        next_index,
        chunk_seconds=30.0,
        overlap_seconds=3.0,
        min_tail_seconds=1.0,
    )
    assert tail == ChunkSpan(next_index, start, recorded)


def test_short_chunk_params_for_tests() -> None:
    # 数秒の wav 向けに定数を小さく渡せる
    span = chunk_span(0, chunk_seconds=4.0, overlap_seconds=1.0)
    assert span.end == 4.0
    assert chunk_ready_samples(1, chunk_seconds=4.0, overlap_seconds=1.0) == 112_000
