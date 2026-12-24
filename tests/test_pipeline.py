"""pipeline の統合テスト(偽 Transcriber)。"""

from __future__ import annotations

import math
import queue
import sys
import threading
import time
import wave
from collections.abc import Callable
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from loopscribe.audio.wavfile import WavFileSource
from loopscribe.chunker import OwnershipBounds
from loopscribe.output import AbsoluteSegment, ConsoleSink, MultiSink, TxtSink
from loopscribe.pipeline import PipelineProgress, TranscriptionPipeline, owned_part
from loopscribe.transcriber import FakeTranscriber, Segment, Word


def _write_silence_wav(path: Path, *, seconds: float, sample_rate: int = 16_000) -> None:
    n = int(seconds * sample_rate)
    pcm = np.zeros(n, dtype="<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _run_pipeline(
    wav_path: Path,
    transcriber: FakeTranscriber,
    *,
    chunk_seconds: float = 4.0,
    overlap_seconds: float = 1.0,
    min_tail_seconds: float = 1.0,
    sink=None,
    console: Console | None = None,
) -> tuple[int, list[str], PipelineProgress]:
    stream = StringIO()
    console = console or Console(file=stream, force_terminal=False, width=120, highlight=False)
    lines: list[str] = []

    class CollectSink:
        def write(self, segment: AbsoluteSegment) -> None:
            lines.append(segment.text)

        def close(self) -> None:
            return

    stop = threading.Event()
    source = WavFileSource(wav_path, block_frames=512)
    progress = PipelineProgress()
    pipeline = TranscriptionPipeline(
        source,
        transcriber,
        sink if sink is not None else CollectSink(),
        stop_event=stop,
        console=console,
        sample_rate=16_000,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        min_tail_seconds=min_tail_seconds,
        lag_warn_seconds=10_000.0,
        buffer_warn_mb=10_000.0,
        wait_timeout=0.05,
        progress=progress,
    )
    code = pipeline.run()
    return code, lines, progress


def test_pipeline_emits_owned_segments_without_dupes(tmp_path: Path) -> None:
    """重なり境界のセグメントは後続チャンクだけが採用する。"""
    wav = tmp_path / "a.wav"
    _write_silence_wav(wav, seconds=7.0)

    # chunk=4, overlap=1, step=3
    # chunk0 担当 [0, 3.5), chunk1 最終 [3.5, inf)
    # abs 3.6 は chunk0 からは除外、chunk1 から採用
    fake = FakeTranscriber(
        [
            [Segment(start=3.6, end=3.8, text="境界A"), Segment(start=1.0, end=1.2, text="前半")],
            [Segment(start=0.6, end=0.8, text="境界A"), Segment(start=2.0, end=2.2, text="後半")],
        ]
    )
    code, lines, progress = _run_pipeline(wav, fake)
    assert code == 0
    assert lines == ["前半", "境界A", "後半"]
    assert progress.processed_seconds == pytest.approx(7.0, abs=0.05)
    assert len(fake.calls) == 2


def _words(chunk_start: float, *items: tuple[float, str]) -> tuple[Word, ...]:
    """(絶対開始秒, 文字列) の列から、チャンク内の相対時刻の語を作る(長さは0.2秒)。"""
    return tuple(Word(start=t - chunk_start, end=t - chunk_start + 0.2, text=s) for t, s in items)


def test_owned_part_keeps_only_words_in_bounds() -> None:
    seg = Segment(
        start=2.8,
        end=4.1,
        text="あいうえ",
        words=_words(0.0, (2.8, "あ"), (3.2, "い"), (3.6, "う"), (3.9, "え")),
    )
    owned = owned_part(seg, chunk_start=0.0, bounds=OwnershipBounds(lo=0.0, hi=3.5))
    assert owned is not None
    assert owned.start == pytest.approx(2.8)
    assert owned.end == pytest.approx(3.4)
    assert owned.text == "あい"


def test_owned_part_uses_first_owned_word_start_and_strips() -> None:
    seg = Segment(
        start=0.1,
        end=1.1,
        text="いうえ",
        words=_words(3.0, (3.2, " い"), (3.6, " う"), (3.9, "え ")),
    )
    owned = owned_part(seg, chunk_start=3.0, bounds=OwnershipBounds(lo=3.5, hi=math.inf))
    assert owned is not None
    assert owned.start == pytest.approx(3.6)
    assert owned.end == pytest.approx(4.1)
    assert owned.text == "うえ"


def test_owned_part_returns_none_when_no_word_in_bounds() -> None:
    seg = Segment(start=0.1, end=0.5, text="い", words=_words(3.0, (3.2, "い")))
    assert owned_part(seg, chunk_start=3.0, bounds=OwnershipBounds(lo=3.5, hi=math.inf)) is None


def test_owned_part_returns_none_when_owned_words_are_blank() -> None:
    seg = Segment(start=0.6, end=1.0, text="x", words=_words(3.0, (3.6, " "), (3.9, "")))
    assert owned_part(seg, chunk_start=3.0, bounds=OwnershipBounds(lo=3.5, hi=math.inf)) is None


def test_owned_part_falls_back_to_segment_start_without_words() -> None:
    seg = Segment(start=0.6, end=0.8, text="境界")
    bounds = OwnershipBounds(lo=3.5, hi=math.inf)
    assert owned_part(seg, chunk_start=3.0, bounds=bounds) == AbsoluteSegment(
        start=3.6, end=3.8, text="境界"
    )
    assert owned_part(seg, chunk_start=2.0, bounds=bounds) is None


def test_pipeline_splits_boundary_segment_by_words(tmp_path: Path) -> None:
    """境目をまたぐセグメントは語単位で分かれ、重複も欠落も出ない。"""
    wav = tmp_path / "w.wav"
    _write_silence_wav(wav, seconds=7.0)

    # chunk=4, overlap=1, step=3。chunk0 [0, 4] の担当 [0, 3.5)、chunk1 [3, 7] の担当 [3.5, inf)
    # 両チャンクとも、境目をまたぐ発話を1つのセグメントとして返す。
    # chunk1 のセグメントの開始(abs 3.1)は chunk0 の担当範囲に寄っている(Issue #12 の状況)
    fake = FakeTranscriber(
        [
            [
                Segment(start=1.0, end=1.4, text="前半", words=_words(0.0, (1.0, "前半"))),
                Segment(
                    start=2.8,
                    end=4.0,
                    text="あいうえ",
                    words=_words(0.0, (2.8, "あ"), (3.2, "い"), (3.6, "う"), (3.8, "え")),
                ),
            ],
            [
                Segment(
                    start=0.1,
                    end=1.1,
                    text="いうえお",
                    words=_words(3.0, (3.2, "い"), (3.6, "う"), (3.8, "え"), (4.0, "お")),
                ),
                Segment(start=2.0, end=2.4, text="後半", words=_words(3.0, (5.0, "後半"))),
            ],
        ]
    )
    segments: list[AbsoluteSegment] = []

    class CollectSink:
        def write(self, segment: AbsoluteSegment) -> None:
            segments.append(segment)

        def close(self) -> None:
            return

    code, _lines, _progress = _run_pipeline(wav, fake, sink=CollectSink())
    assert code == 0
    assert [s.text for s in segments] == ["前半", "あい", "うえお", "後半"]
    assert [s.start for s in segments] == pytest.approx([1.0, 2.8, 3.6, 5.0])
    assert "".join(s.text for s in segments) == "前半あいうえお後半"


def test_pipeline_processes_tail_chunk(tmp_path: Path) -> None:
    wav = tmp_path / "b.wav"
    # 5秒: chunk0 [0,4] の終端を超えた長さが1秒 ≥ min_tail → 端数 [3,5]
    _write_silence_wav(wav, seconds=5.0)
    fake = FakeTranscriber(
        [
            [Segment(start=0.5, end=0.7, text="一")],
            # 端数チャンク開始が 3 秒、担当下限は 3.5 なので start=0.6 → abs 3.6
            [Segment(start=0.6, end=0.8, text="尾")],
        ]
    )
    code, lines, _progress = _run_pipeline(wav, fake, min_tail_seconds=1.0)
    assert code == 0
    assert lines == ["一", "尾"]
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    ("seconds", "n_chunks"),
    [(4.0, 1), (4.9, 1), (7.0, 2), (7.9, 2)],
)
def test_pipeline_does_not_retranscribe_covered_overlap(
    tmp_path: Path, seconds: float, n_chunks: int
) -> None:
    """前のチャンクの終端を超えた長さが短ければ、端数を推論せず、前のチャンクを最終にする。"""
    wav = tmp_path / "e.wav"
    _write_silence_wav(wav, seconds=seconds)
    # 各チャンクの末尾の重なり区間(チャンク内 3.6秒)の語
    fake = FakeTranscriber(
        [[Segment(start=3.6, end=3.8, text=f"末尾{i}")] for i in range(n_chunks + 1)]
    )
    code, lines, progress = _run_pipeline(wav, fake)
    assert code == 0
    assert len(fake.calls) == n_chunks
    # 最終チャンク以外の末尾の語は、次のチャンクの担当なので出ない
    assert lines == [f"末尾{n_chunks - 1}"]
    assert progress.processed_seconds == pytest.approx(seconds)


def test_pipeline_does_not_spin_when_ready_samples_round_down(tmp_path: Path) -> None:
    """チャンク長がサンプル位置に割り切れなくても、待ちと判定がずれずに処理する。"""
    wav = tmp_path / "f.wav"
    _write_silence_wav(wav, seconds=4.0)
    fake = _GatedTranscriber()
    stop = threading.Event()

    class SilentAfterAudioSource(_CountingSource):
        def __iter__(self):
            yield from super().__iter__()
            stop.wait()

    pipeline = TranscriptionPipeline(
        SilentAfterAudioSource(40),
        fake,
        MultiSink([]),
        stop_event=stop,
        console=_silent_console(),
        chunk_seconds=4.00001,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
    )
    runner, result = _start_pipeline(pipeline)
    try:
        # 録音を止める前に、チャンク0の推論が始まる
        assert fake.called.wait(timeout=5.0)
    finally:
        fake.release.set()
        stop.set()
        runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]


def test_pipeline_skips_chunk_on_transcriber_error(tmp_path: Path) -> None:
    wav = tmp_path / "c.wav"
    # 7秒: chunk0 [0,4] と chunk1 [3,7]
    _write_silence_wav(wav, seconds=7.0)
    warnings: list[str] = []
    fake = FakeTranscriber(
        [
            [Segment(start=0.1, end=0.2, text="失敗する分")],
            [Segment(start=1.0, end=1.2, text="次のチャンク")],
        ],
        error_on_call=0,
    )
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    stop = threading.Event()
    source = WavFileSource(wav)
    pipeline = TranscriptionPipeline(
        source,
        fake,
        ConsoleSink(console),
        stop_event=stop,
        console=console,
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        min_tail_seconds=1.0,
        wait_timeout=0.05,
        on_warning=warnings.append,
    )
    assert pipeline.run() == 0
    assert len(warnings) == 1
    assert "スキップ" in warnings[0]
    assert len(fake.calls) == 2
    assert "次のチャンク" in stream.getvalue()
    assert "失敗する分" not in stream.getvalue()
    assert pipeline.progress.processed_seconds == pytest.approx(7.0)


def test_pipeline_stop_processes_all_backlog_chunks() -> None:
    """停止の指示で取得を止め、溜まっていた複数チャンクをすべて処理する。"""
    stop = threading.Event()

    class ResumingAfterStopSource(_CountingSource):
        """10秒分を返し、停止の指示の後も返し続ける(close されたら終える)。"""

        def __iter__(self):
            for i, block in enumerate(super().__iter__()):
                if i == 100:
                    assert stop.wait(timeout=10.0)
                yield block

    source = ResumingAfterStopSource(200)
    # 各チャンクの担当範囲に入る位置(チャンク内 1.0秒)の語
    fake = _GatedTranscriber([[Segment(start=1.0, end=1.2, text=f"チャンク{i}")] for i in range(3)])
    sink = _ListSink()
    pipeline = TranscriptionPipeline(
        source,
        fake,
        sink,
        stop_event=stop,
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
    )
    runner, result = _start_pipeline(pipeline)
    try:
        # チャンク0の推論を止めたまま、10秒分を溜めてから停止する
        assert fake.called.wait(timeout=5.0)
        _wait_until(lambda: pipeline.progress.recorded_seconds >= 9.95)
        stop.set()
    finally:
        fake.release.set()
        runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    # 停止後は、残りのブロックを読まない
    assert source.blocks_yielded < 200
    assert len(fake.calls) == 3
    assert sink.texts == ["チャンク0", "チャンク1", "チャンク2"]
    assert pipeline.progress.processed_seconds == pytest.approx(pipeline.progress.recorded_seconds)


def test_pipeline_stop_while_source_silent_flushes_and_exits() -> None:
    """ブロックが来ない(無音の WASAPI 相当)ときに stop しても、残りを出力して終わる。"""
    stop = threading.Event()

    class SilentAfterAudioSource:
        """4秒分を返したあと、close されるまでブロックを返さずに待つ。"""

        sample_rate = 16_000
        channels = 1

        def __init__(self) -> None:
            self._closed = threading.Event()

        def open(self) -> None:
            pass

        def __iter__(self):
            for _ in range(40):
                yield np.zeros((1_600, 1), dtype=np.float32)
            self._closed.wait()

        def close(self) -> None:
            self._closed.set()

    lines: list[str] = []

    class CollectSink:
        def write(self, segment: AbsoluteSegment) -> None:
            lines.append(segment.text)

        def close(self) -> None:
            return

    fake = FakeTranscriber([[Segment(start=0.5, end=0.7, text="未出力")]])
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    pipeline = TranscriptionPipeline(
        SilentAfterAudioSource(),
        fake,
        CollectSink(),
        stop_event=stop,
        console=console,
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        min_tail_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
    )
    result: list[int] = []
    runner = threading.Thread(target=lambda: result.append(pipeline.run()), daemon=True)
    runner.start()

    deadline = time.monotonic() + 5.0
    while not fake.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert fake.calls, "最初のチャンクが処理されていない"
    # 担当範囲の上限より前の本文は、次のチャンクを待たずに出力する
    while not lines and time.monotonic() < deadline:
        time.sleep(0.01)
    assert lines == ["未出力"]

    stop.set()
    runner.join(timeout=5.0)
    assert not runner.is_alive(), "stop 後にパイプラインが終了しない"
    assert result == [0]
    assert lines == ["未出力"]


def _crossing_segment() -> Segment:
    """chunk=4、overlap=1 のチャンク0で、担当範囲の上限(3.5秒)をまたぐセグメント。"""
    return Segment(
        start=2.8,
        end=4.0,
        text="あいうえ",
        words=_words(0.0, (2.8, "あ"), (3.2, "い"), (3.6, "う"), (3.8, "え")),
    )


class _ListSink:
    def __init__(self) -> None:
        self.segments: list[AbsoluteSegment] = []

    @property
    def texts(self) -> list[str]:
        return [s.text for s in self.segments]

    def write(self, segment: AbsoluteSegment) -> None:
        self.segments.append(segment)

    def close(self) -> None:
        return


def test_pipeline_holds_only_words_after_upper_bound_until_stop() -> None:
    """上限より前の語はすぐに出力し、以降の語は最終チャンクと分かったときに別の行で出力する。"""
    stop = threading.Event()

    class SilentAfterAudioSource(_CountingSource):
        def __iter__(self):
            yield from super().__iter__()
            stop.wait()

    sink = _ListSink()
    pipeline = TranscriptionPipeline(
        SilentAfterAudioSource(40),
        FakeTranscriber([[_crossing_segment()]]),
        sink,
        stop_event=stop,
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
    )
    runner, result = _start_pipeline(pipeline)
    try:
        deadline = time.monotonic() + 5.0
        while pipeline.progress.processed_seconds < 4.0 and time.monotonic() < deadline:
            time.sleep(0.01)
        # 録音を止める前に、出力も進捗もチャンク0の分まで進む
        assert pipeline.progress.processed_seconds == pytest.approx(4.0)
        assert sink.texts == ["あい"]
    finally:
        stop.set()
        runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    assert sink.texts == ["あい", "うえ"]
    assert [s.start for s in sink.segments] == pytest.approx([2.8, 3.6])


@pytest.mark.parametrize("n_blocks", [50, 70])
def test_pipeline_outputs_held_words_when_next_chunk_fails(n_blocks: int) -> None:
    """次のチャンク(5秒は端数、7秒は通常)の推論に失敗したら、保持していた語を出力する。"""
    sink = _ListSink()
    pipeline = TranscriptionPipeline(
        _CountingSource(n_blocks),
        FakeTranscriber([[_crossing_segment()]], error_on_call=1),
        sink,
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
        on_warning=lambda _message: None,
    )
    assert pipeline.run() == 0
    assert sink.texts == ["あい", "うえ"]


def test_pipeline_known_last_chunk_is_not_split() -> None:
    """推論が終わる前に録音が終わっていれば、最終チャンクの行は上限で分けない。"""
    sink = _ListSink()
    fake = _GatedTranscriber([[_crossing_segment()]])
    pipeline = TranscriptionPipeline(
        _CountingSource(40),
        fake,
        sink,
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
    )
    runner, result = _start_pipeline(pipeline)
    try:
        assert fake.called.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while pipeline._capture.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not pipeline._capture.is_alive()
    finally:
        fake.release.set()
        runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    assert sink.texts == ["あいうえ"]


class _CountingSource:
    """0.1秒のブロックを `n_blocks` 個返す。返した数を数える。close されたら終える。"""

    sample_rate = 16_000
    channels = 1

    def __init__(self, n_blocks: int) -> None:
        self._n_blocks = n_blocks
        self.blocks_yielded = 0
        self._closed = False

    def open(self) -> None:
        pass

    def __iter__(self):
        for _ in range(self._n_blocks):
            if self._closed:
                break
            self.blocks_yielded += 1
            yield np.zeros((1_600, 1), dtype=np.float32)

    def close(self) -> None:
        self._closed = True


class _GatedTranscriber(FakeTranscriber):
    """呼ばれたことを知らせ、`release` がセットされるまで推論を終えない。"""

    def __init__(self, responses: list[list[Segment]] | None = None) -> None:
        super().__init__(responses)
        self.called = threading.Event()
        self.release = threading.Event()

    def transcribe(self, samples: np.ndarray) -> list[Segment]:
        result = super().transcribe(samples)
        self.called.set()
        assert self.release.wait(timeout=5.0)
        return result


def _start_pipeline(pipeline: TranscriptionPipeline) -> tuple[threading.Thread, list[int]]:
    result: list[int] = []
    runner = threading.Thread(target=lambda: result.append(pipeline.run()), daemon=True)
    runner.start()
    return runner, result


def _wait_until(condition: Callable[[], bool], *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def _silent_console() -> Console:
    return Console(file=StringIO(), force_terminal=False, width=120, highlight=False)


@pytest.mark.parametrize("transcribe_start_delay", [0.0, 0.2])
def test_pipeline_read_ahead_limits_capture(
    transcribe_start_delay: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """推論に渡していない音声が上限に達したら、取得を待たせる。

    transcribe スレッドの開始が遅れても、上限を超えて読まない。
    """
    source = _CountingSource(300)
    fake = _GatedTranscriber()
    pipeline = TranscriptionPipeline(
        source,
        fake,
        MultiSink([]),
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
        read_ahead_seconds=8.0,
    )
    start = pipeline._transcribe_thread.start

    def _delayed_start() -> None:
        time.sleep(transcribe_start_delay)
        start()

    monkeypatch.setattr(pipeline._transcribe_thread, "start", _delayed_start)
    runner, result = _start_pipeline(pipeline)

    assert fake.called.wait(timeout=5.0)
    _wait_until(lambda: source.blocks_yielded >= 120)
    # 上限を超えて読み進まないことを確かめるために、少し待つ
    time.sleep(0.3)
    # チャンク0(0〜4秒)を推論中。読み込みは 4 + 8 秒で止まる
    assert source.blocks_yielded * 0.1 == pytest.approx(12.0, abs=0.2)

    fake.release.set()
    runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    assert source.blocks_yielded == 300
    assert pipeline.progress.processed_seconds == pytest.approx(30.0, abs=0.05)


def test_pipeline_read_ahead_must_cover_chunk() -> None:
    with pytest.raises(ValueError, match="read_ahead_seconds"):
        TranscriptionPipeline(
            _CountingSource(1),
            FakeTranscriber(),
            MultiSink([]),
            stop_event=threading.Event(),
            console=_silent_console(),
            chunk_seconds=4.0,
            overlap_seconds=1.0,
            read_ahead_seconds=3.0,
        )


def test_pipeline_stop_without_backlog_outputs_current_chunk_only() -> None:
    """停止の指示で、処理中のチャンクを終えたら、そこまでを出力して残りは処理しない。"""
    stop = threading.Event()
    source = _CountingSource(300)
    # チャンク0の 3.8秒の語は、通常ならチャンク1の担当(3.5秒〜)。中断時は最終チャンクとして出す
    fake = _GatedTranscriber(
        [
            [
                Segment(start=1.0, end=1.2, text="前半", words=_words(0.0, (1.0, "前半"))),
                Segment(start=3.8, end=4.0, text="境目", words=_words(0.0, (3.8, "境目"))),
            ],
            [Segment(start=2.0, end=2.2, text="未処理")],
        ]
    )
    segments: list[AbsoluteSegment] = []

    class CollectSink:
        def write(self, segment: AbsoluteSegment) -> None:
            segments.append(segment)

        def close(self) -> None:
            return

    pipeline = TranscriptionPipeline(
        source,
        fake,
        CollectSink(),
        stop_event=stop,
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
        read_ahead_seconds=8.0,
        process_backlog_on_stop=False,
    )
    runner, result = _start_pipeline(pipeline)

    assert fake.called.wait(timeout=5.0)
    stop.set()
    fake.release.set()
    runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    assert len(fake.calls) == 1
    assert [s.text for s in segments] == ["前半", "境目"]
    assert source.blocks_yielded < 300
    assert pipeline.progress.processed_seconds == pytest.approx(4.0)


def test_pipeline_capture_failure_still_processes_backlog_without_backlog_mode() -> None:
    """取得の失敗による停止では、ファイル入力でも残りを処理する(終了コード1)。"""

    class FailingSource(_CountingSource):
        def __iter__(self):
            yield from super().__iter__()
            raise OSError("read error")

    lines: list[str] = []

    class CollectSink:
        def write(self, segment: AbsoluteSegment) -> None:
            lines.append(segment.text)

        def close(self) -> None:
            return

    fake = FakeTranscriber(
        [[Segment(start=0.5, end=0.7, text="一")], [Segment(start=1.0, end=1.2, text="二")]]
    )
    pipeline = TranscriptionPipeline(
        FailingSource(70),
        fake,
        CollectSink(),
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        read_ahead_seconds=8.0,
        process_backlog_on_stop=False,
        on_warning=lambda _message: None,
    )
    assert pipeline.run() == 1
    assert lines == ["一", "二"]


def test_pipeline_no_buffer_warning_when_only_total_exceeds() -> None:
    """録音の累計が閾値を超えても、保持量が閾値以下なら警告しない。"""
    warnings: list[str] = []
    pipeline = TranscriptionPipeline(
        _CountingSource(300),
        FakeTranscriber(),
        MultiSink([]),
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        lag_warn_seconds=10_000.0,
        # 累計は30秒(約0.92MB)。保持量は先読みの上限により約8秒(約0.25MB)までに収まる
        buffer_warn_mb=0.3,
        wait_timeout=0.05,
        read_ahead_seconds=4.0,
        on_warning=warnings.append,
    )
    assert pipeline.run() == 0
    assert pipeline.progress.recorded_seconds == pytest.approx(30.0, abs=0.05)
    assert warnings == []


def test_pipeline_warns_once_when_held_buffer_exceeds() -> None:
    """保持量が閾値を超えたら1回だけ警告し、音声は破棄せず最後まで処理する。"""
    warnings: list[str] = []
    fake = _GatedTranscriber()
    pipeline = TranscriptionPipeline(
        _CountingSource(300),
        fake,
        MultiSink([]),
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        lag_warn_seconds=10_000.0,
        buffer_warn_mb=0.3,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
        on_warning=warnings.append,
    )
    runner, result = _start_pipeline(pipeline)

    # 最初の推論を止めたまま、30秒分(約0.92MB)をすべて溜める
    deadline = time.monotonic() + 4.0
    while pipeline.progress.recorded_seconds < 29.95 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pipeline.progress.recorded_seconds == pytest.approx(30.0, abs=0.05)

    fake.release.set()
    runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    assert len(warnings) == 1
    assert "音声バッファ" in warnings[0]
    assert pipeline.progress.processed_seconds == pytest.approx(30.0, abs=0.05)


def test_pipeline_writes_txt(tmp_path: Path) -> None:
    wav = tmp_path / "d.wav"
    out = tmp_path / "out.txt"
    _write_silence_wav(wav, seconds=4.0)
    fake = FakeTranscriber([[Segment(start=0.5, end=1.0, text="こんにちは")]])
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    sink = MultiSink(
        [
            ConsoleSink(console),
            TxtSink(out, started_at=datetime(2026, 11, 3, 12, 0, 0), model_name="fake"),
        ]
    )
    code, _lines, _progress = _run_pipeline(wav, fake, sink=sink, console=console)
    assert code == 0
    text = out.read_text(encoding="utf-8")
    assert "# loopscribe 開始:" in text
    assert "[00:00:00] こんにちは" in text


class _FailingWriteSink:
    """書き込みのたびに失敗する Sink。"""

    def __init__(self, error: BaseException) -> None:
        self._error = error
        self.writes = 0

    def write(self, segment: AbsoluteSegment) -> None:
        self.writes += 1
        raise self._error

    def close(self) -> None:
        return


@pytest.mark.parametrize("error", [OSError("disk full"), SystemExit(1)])
@pytest.mark.parametrize("process_backlog_on_stop", [True, False])
def test_pipeline_write_failure_stops_and_processes_backlog(
    error: BaseException, process_backlog_on_stop: bool
) -> None:
    """書き込みに失敗したら、警告を1回出して停止し、残りを他の出力先に書いて終了コード1。"""
    stop = threading.Event()
    failing = _FailingWriteSink(error)
    lines: list[str] = []

    class CollectSink:
        def write(self, segment: AbsoluteSegment) -> None:
            lines.append(segment.text)

        def close(self) -> None:
            return

    fake = _GatedTranscriber(
        [[Segment(start=0.5, end=0.7, text="一")], [Segment(start=1.0, end=1.2, text="二")]]
    )
    warnings: list[str] = []
    pipeline = TranscriptionPipeline(
        _CountingSource(3000),
        fake,
        MultiSink([failing, CollectSink()]),
        stop_event=stop,
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        lag_warn_seconds=0.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
        read_ahead_seconds=8.0,
        process_backlog_on_stop=process_backlog_on_stop,
        on_warning=warnings.append,
    )
    runner, result = _start_pipeline(pipeline)
    try:
        # 失敗で取得が止まる前に、次のチャンクの分まで取得しておく(先読みの上限の 4 + 8 秒)
        assert fake.called.wait(timeout=5.0)
        _wait_until(lambda: pipeline.progress.recorded_seconds >= 11.95)
    finally:
        fake.release.set()
        runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [1]
    assert stop.is_set()
    assert failing.writes == 2
    assert lines == ["一", "二"]
    assert len(warnings) == 1
    assert "出力の書き込みに失敗" in warnings[0]
    assert pipeline.progress.processed_seconds < 300.0


def test_pipeline_close_failure_returns_1() -> None:
    class FailingCloseSink:
        def write(self, segment: AbsoluteSegment) -> None:
            return

        def close(self) -> None:
            raise OSError("close error")

    warnings: list[str] = []
    pipeline = TranscriptionPipeline(
        _CountingSource(10),
        FakeTranscriber(),
        FailingCloseSink(),
        stop_event=threading.Event(),
        console=_silent_console(),
        wait_timeout=0.05,
        on_warning=warnings.append,
    )
    assert pipeline.run() == 1
    assert pipeline.progress.exit_code == 1
    assert len(warnings) == 1
    assert "close error" in warnings[0]


def test_pipeline_transcribe_thread_crash_stops_and_returns_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """transcribe スレッドが想定外の例外で止まったら、録音を停止して終了コード1。"""

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("unexpected")

    monkeypatch.setattr("loopscribe.pipeline.tail_span_after_stop", _raise)
    stop = threading.Event()
    warnings: list[str] = []
    pipeline = TranscriptionPipeline(
        _CountingSource(10),
        FakeTranscriber(),
        MultiSink([]),
        stop_event=stop,
        console=_silent_console(),
        wait_timeout=0.05,
        on_warning=warnings.append,
    )
    assert pipeline.run() == 1
    assert stop.is_set()
    assert len(warnings) == 1
    assert "unexpected" in warnings[0]


class _BrokenFile(StringIO):
    """`broken` を立てた後は、書き込みに失敗する出力先。"""

    broken = False

    def write(self, text: str) -> int:
        if self.broken:
            raise OSError("disk full")
        return super().write(text)


@pytest.mark.parametrize("quiet", [False, True])
def test_pipeline_broken_console_warns_to_stderr_and_returns_1(
    quiet: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """警告をコンソールに出せなければ、stderr に出して停止し、終了コード1。

    `quiet` は、パイプが閉じた後の rich の Console(例外なしで捨てる)に当たる。
    """
    stderr = StringIO()
    monkeypatch.setattr(sys, "__stderr__", stderr)
    file = _BrokenFile()
    file.broken = True
    console = Console(file=file, force_terminal=False, width=120, quiet=quiet)
    stop = threading.Event()
    pipeline = TranscriptionPipeline(
        _CountingSource(70),
        FakeTranscriber(error_on_call=0),
        MultiSink([]),
        stop_event=stop,
        console=console,
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        lag_warn_seconds=0.0,
        wait_timeout=0.05,
    )
    assert pipeline.run() == 1
    assert stop.is_set()
    assert "推論に失敗" in stderr.getvalue()


def test_pipeline_user_interrupt_after_write_failure_skips_backlog() -> None:
    """出力の失敗の後でも、ユーザーが中断したら残りは処理しない。"""
    interrupt = threading.Event()

    class InterruptingSink:
        def write(self, segment: AbsoluteSegment) -> None:
            interrupt.set()
            raise OSError("broken")

        def close(self) -> None:
            return

    fake = FakeTranscriber(
        [[Segment(start=0.5, end=0.7, text="一")], [Segment(start=1.0, end=1.2, text="二")]]
    )
    pipeline = TranscriptionPipeline(
        _CountingSource(300),
        fake,
        InterruptingSink(),
        stop_event=threading.Event(),
        interrupt_event=interrupt,
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        wait_timeout=0.05,
        read_ahead_seconds=8.0,
        process_backlog_on_stop=False,
        on_warning=lambda _message: None,
    )
    assert pipeline.run() == 1
    # チャンク0の推論の直後の書き込み(中断)で、以降のチャンクは推論しない
    assert len(fake.calls) == 1


def test_pipeline_continues_when_error_message_has_brackets(tmp_path: Path) -> None:
    """例外文の角括弧でコンソール表示が失敗せず、スキップして継続する。"""

    class BracketErrorTranscriber(FakeTranscriber):
        def transcribe(self, *args: object, **kwargs: object) -> list[Segment]:
            raise RuntimeError("[/tmp/x]")

    wav = tmp_path / "c.wav"
    _write_silence_wav(wav, seconds=4.0)
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=200, highlight=False)
    pipeline = TranscriptionPipeline(
        WavFileSource(wav),
        BracketErrorTranscriber([]),
        ConsoleSink(console),
        stop_event=threading.Event(),
        console=console,
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        min_tail_seconds=1.0,
        wait_timeout=0.05,
    )
    assert pipeline.run() == 0
    assert "[/tmp/x]" in stream.getvalue()


def test_pipeline_warns_lag_once_per_multiple() -> None:
    """遅れが閾値の倍数を超えるたびに、1回だけ警告する。"""

    class FedSource(_CountingSource):
        """`feed` で指示した秒数だけブロックを返す。"""

        def __init__(self) -> None:
            super().__init__(0)
            self._seconds: queue.Queue[float | None] = queue.Queue()

        def feed(self, seconds: float | None) -> None:
            self._seconds.put(seconds)

        def __iter__(self):
            while (seconds := self._seconds.get(timeout=10.0)) is not None:
                yield np.zeros((round(seconds * 16_000), 1), dtype=np.float32)

    class SteppedTranscriber(FakeTranscriber):
        """`step` するまで推論を終えない。"""

        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Semaphore(0)
            self.release = threading.Semaphore(0)

        def transcribe(self, samples: np.ndarray) -> list[Segment]:
            self.entered.release()
            assert self.release.acquire(timeout=10.0)
            return super().transcribe(samples)

    source = FedSource()
    fake = SteppedTranscriber()
    warnings: list[str] = []
    pipeline = TranscriptionPipeline(
        source,
        fake,
        MultiSink([]),
        stop_event=threading.Event(),
        console=_silent_console(),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
        lag_warn_seconds=10.0,
        wait_timeout=0.05,
        ui_refresh_seconds=0.05,
        on_warning=warnings.append,
    )
    recorded = 0.0

    def _feed_until(total: float) -> None:
        nonlocal recorded
        source.feed(total - recorded)
        recorded = total
        _wait_until(lambda: pipeline.progress.recorded_seconds >= total - 0.05)

    def _finish_chunk() -> int:
        """推論中のチャンクを終え、次のチャンクの推論が始まった時点の警告の数を返す。"""
        fake.release.release()
        assert fake.entered.acquire(timeout=5.0)
        return len(warnings)

    runner, result = _start_pipeline(pipeline)
    try:
        _feed_until(15.0)
        assert fake.entered.acquire(timeout=5.0)
        # チャンクの終端は 4, 7, 10, 13, 16 秒。遅れ = 録音 - 終端
        assert _finish_chunk() == 1  # 遅れ 11秒: 1倍を超えた
        assert _finish_chunk() == 1  # 遅れ 8秒: 閾値を下回る
        _feed_until(25.0)
        assert _finish_chunk() == 1  # 遅れ 15秒: 1倍は警告済み
        _feed_until(34.0)
        assert _finish_chunk() == 2  # 遅れ 21秒: 2倍を超えた
        _feed_until(58.0)
        assert _finish_chunk() == 3  # 遅れ 42秒: 一度に複数の倍数を超えても1回
    finally:
        source.feed(None)
        fake.release.release(100)
        runner.join(timeout=5.0)
    assert not runner.is_alive()
    assert result == [0]
    assert len(warnings) == 3
    assert all("文字起こしの遅れ" in w for w in warnings)
