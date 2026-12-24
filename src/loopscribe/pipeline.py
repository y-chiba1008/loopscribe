"""取得・変換・チャンク文字起こし・出力のパイプライン。取得は `capture.AudioCapture` に任せる。"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from rich.console import Console

from loopscribe.audio.source import AudioSource
from loopscribe.buffer import AudioBuffer
from loopscribe.capture import AudioCapture
from loopscribe.chunker import (
    ChunkSpan,
    OwnershipBounds,
    chunk_ready_samples,
    chunk_span,
    ownership_bounds,
    step_seconds,
    tail_span_after_stop,
)
from loopscribe.constants import (
    BUFFER_WARN_MB,
    CHUNK_SECONDS,
    LAG_WARN_SECONDS,
    MIN_TAIL_SECONDS,
    OVERLAP_SECONDS,
    SAMPLE_RATE,
    SIGNAL_POLL_SECONDS,
    UI_REFRESH_SECONDS,
)
from loopscribe.output import OUTPUT_ERRORS, AbsoluteSegment, Sink, print_safely, warning_text
from loopscribe.progress import ProgressReporter
from loopscribe.transcriber import Segment, Transcriber


def owned_part(
    segment: Segment,
    *,
    chunk_start: float,
    bounds: OwnershipBounds,
) -> AbsoluteSegment | None:
    """セグメントのうち、チャンクの担当範囲に入る部分を絶対時刻で返す(無ければ None)。

    語があれば、絶対開始時刻が担当範囲に入る語だけを採用する。語が無ければ、
    セグメントの開始時刻で判定する。
    """
    if not segment.words:
        start = chunk_start + segment.start
        if not bounds.contains(start):
            return None
        return AbsoluteSegment(start=start, end=chunk_start + segment.end, text=segment.text)

    words = [w for w in segment.words if bounds.contains(chunk_start + w.start)]
    text = "".join(w.text for w in words).strip()
    if not text:
        return None
    return AbsoluteSegment(
        start=chunk_start + words[0].start,
        end=chunk_start + words[-1].end,
        text=text,
    )


@dataclass
class PipelineProgress:
    """共有の進捗カウンタ(メインスレッドが読む)。"""

    recorded_seconds: float = 0.0
    processed_seconds: float = 0.0
    done: bool = False
    exit_code: int = 0


class TranscriptionPipeline:
    """capture / transcribe スレッドで AudioSource から Sink まで流す。

    ファイル入力では、次の2つを指定する(ライブ入力では使わない)。

    - `read_ahead_seconds`: 推論に渡していない音声がこの秒数を超えたら、capture を待たせる。
      `chunk_seconds` 以上にする(次のチャンクの分を読めないと止まるため)。
    - `process_backlog_on_stop=False`: 停止の指示で、処理中のチャンクを終えたら
      残りを処理せずに終える。取得や出力の失敗による停止では、ライブ入力と同じく残りを処理する。
      ただし出力の失敗の後でも、`interrupt_event`(ユーザーの中断)がセットされたら残りは処理しない。

    出力(Sink)の書き込みに失敗したら、警告を出して録音を停止し、残りを処理して終了コード1にする。
    """

    def __init__(
        self,
        source: AudioSource,
        transcriber: Transcriber,
        sink: Sink,
        *,
        stop_event: threading.Event,
        console: Console,
        interrupt_event: threading.Event | None = None,
        sample_rate: int = SAMPLE_RATE,
        chunk_seconds: float = CHUNK_SECONDS,
        overlap_seconds: float = OVERLAP_SECONDS,
        min_tail_seconds: float = MIN_TAIL_SECONDS,
        lag_warn_seconds: float = LAG_WARN_SECONDS,
        buffer_warn_mb: float = BUFFER_WARN_MB,
        wait_timeout: float = SIGNAL_POLL_SECONDS,
        ui_refresh_seconds: float = UI_REFRESH_SECONDS,
        read_ahead_seconds: float | None = None,
        process_backlog_on_stop: bool = True,
        progress: PipelineProgress | None = None,
        reporter: ProgressReporter | None = None,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        if read_ahead_seconds is not None and read_ahead_seconds < chunk_seconds:
            raise ValueError("read_ahead_seconds は chunk_seconds 以上であること")
        self._transcriber = transcriber
        self._sink = sink
        self._stop_event = stop_event
        self._interrupt_event = interrupt_event
        self._console = console
        self._sample_rate = sample_rate
        self._chunk_seconds = chunk_seconds
        self._overlap_seconds = overlap_seconds
        self._min_tail_seconds = min_tail_seconds
        self._lag_warn_seconds = lag_warn_seconds
        self._buffer_warn_mb = buffer_warn_mb
        self._wait_timeout = wait_timeout
        self._ui_refresh_seconds = ui_refresh_seconds
        self._read_ahead_samples = (
            None if read_ahead_seconds is None else round(read_ahead_seconds * sample_rate)
        )
        self._process_backlog_on_stop = process_backlog_on_stop
        self._progress = progress if progress is not None else PipelineProgress()
        self._reporter = reporter
        self._on_warning = on_warning
        self._buffer = AudioBuffer()
        self._lock = threading.Lock()
        # 推論に渡した音声の終端(サンプル位置)。先読みの上限の判定に使う
        self._consumed_cond = threading.Condition()
        self._consumed_samples = 0
        self._lag_warn_level = 0
        self._buffer_warned = False
        # 出力の失敗、または transcribe スレッドの異常終了
        self._failed = False
        self._transcribe_thread = threading.Thread(
            target=self._run_transcribe, name="transcribe", daemon=True
        )
        self._capture = AudioCapture(
            source,
            self._append_converted,
            stop_event=stop_event,
            on_warning=self._warn,
            on_finish=self._on_capture_finished,
            sample_rate=sample_rate,
        )

    @property
    def progress(self) -> PipelineProgress:
        return self._progress

    def run(self) -> int:
        """パイプラインを実行し、終了コードを返す(0=正常、1=取得・出力などの失敗)。

        メインスレッドは短いタイムアウトで join を繰り返し、プログレスを更新する。
        (Windows でシグナル処理が遅れないようにするため。)
        """
        capture = self._capture
        transcribe = self._transcribe_thread
        # 先読みの上限は transcribe スレッドが動いている間だけ効くので、capture より先に開始する
        transcribe.start()
        capture.start()
        try:
            while capture.is_alive() or transcribe.is_alive():
                self._refresh_reporter()
                capture.close_source_if_stopped()
                if capture.is_alive():
                    capture.join(timeout=self._ui_refresh_seconds)
                else:
                    transcribe.join(timeout=self._ui_refresh_seconds)
            self._refresh_reporter()
        finally:
            try:
                self._sink.close()
            except OUTPUT_ERRORS as exc:
                self._failed = True
                self._warn(f"出力を閉じるのに失敗しました: {exc}")
            with self._lock:
                self._progress.done = True
                self._progress.exit_code = 1 if capture.failed or self._failed else 0
        return self._progress.exit_code

    def _refresh_reporter(self) -> None:
        if self._reporter is None:
            return
        with self._lock:
            processed = self._progress.processed_seconds
            recorded = self._progress.recorded_seconds
        self._reporter.update(processed, recorded)

    def _warn(self, message: str) -> None:
        if self._on_warning is not None:
            self._on_warning(message)
            return
        printed = print_safely(self._console, warning_text(message), plain=f"警告: {message}")
        if not printed:
            # コンソールが使えないことも、出力の失敗として扱う
            self._failed = True
            self._stop_event.set()

    def _append_converted(self, samples: NDArray[np.int16]) -> None:
        self._buffer.append(samples)
        self._refresh_recorded()
        self._maybe_warn_buffer()
        self._wait_for_read_ahead()

    def _wait_for_read_ahead(self) -> None:
        """未処理の音声が先読みの上限を超えている間、capture を待たせる。"""
        limit = self._read_ahead_samples
        if limit is None:
            return
        with self._consumed_cond:
            while (
                self._buffer.total_samples - self._consumed_samples >= limit
                and not self._stop_event.is_set()
                and self._transcribe_thread.is_alive()
            ):
                self._consumed_cond.wait(timeout=self._wait_timeout)

    def _mark_consumed(self, end_sample: int) -> None:
        with self._consumed_cond:
            self._consumed_samples = max(self._consumed_samples, end_sample)
            self._consumed_cond.notify_all()

    def _interrupted(self) -> bool:
        """停止の指示で、残りを処理せずに終えるか。"""
        if self._process_backlog_on_stop or not self._stop_event.is_set():
            return False
        if self._capture.failed:
            return False
        # 出力の失敗による停止では残りを処理する。その後のユーザーの中断には従う
        user_interrupted = self._interrupt_event is not None and self._interrupt_event.is_set()
        return not self._failed or user_interrupted

    def _on_capture_finished(self) -> None:
        self._buffer.close()
        self._refresh_recorded()

    def _refresh_recorded(self) -> None:
        recorded = self._buffer.total_samples / self._sample_rate
        with self._lock:
            self._progress.recorded_seconds = recorded
            if self._progress.processed_seconds > recorded:
                self._progress.processed_seconds = recorded

    def _maybe_warn_buffer(self) -> None:
        bytes_used = self._buffer.held_samples * 2
        mb = bytes_used / (1024 * 1024)
        if mb > self._buffer_warn_mb and not self._buffer_warned:
            self._buffer_warned = True
            self._warn(
                f"音声バッファが {mb:.0f}MB を超えました"
                f"(閾値 {self._buffer_warn_mb:.0f}MB)。破棄はしません。"
            )

    def _run_transcribe(self) -> None:
        """transcribe スレッドの本体。異常終了したら、録音を停止する。"""
        try:
            self._transcribe_loop()
        except OUTPUT_ERRORS as exc:
            self._failed = True
            self._stop_event.set()
            self._warn(f"文字起こしに失敗したため録音を停止します: {exc}")

    def _write_segment(self, segment: AbsoluteSegment) -> None:
        """Sink に書く。失敗したら録音を停止する(残りの処理と書き込みは続ける)。"""
        try:
            self._sink.write(segment)
        except OUTPUT_ERRORS as exc:
            if self._failed:
                return
            self._failed = True
            self._stop_event.set()
            self._warn(f"出力の書き込みに失敗したため録音を停止します: {exc}")

    def _transcribe_loop(self) -> None:
        index = 0
        # 直前のチャンクの、担当範囲の上限以降の本文。最終チャンクと分かったときだけ出力する
        held: list[AbsoluteSegment] = []

        while True:
            if self._interrupted():
                break
            need = self._ready_samples(index)
            while not self._buffer.wait_for(need, timeout=self._wait_timeout):
                if self._buffer.closed or self._interrupted():
                    break
            if self._interrupted():
                break
            if self._buffer.total_samples >= need:
                span = chunk_span(
                    index,
                    chunk_seconds=self._chunk_seconds,
                    overlap_seconds=self._overlap_seconds,
                )
                held = self._process_chunk(span, held)
                index += 1
                continue
            if self._buffer.closed:
                break

        total = self._buffer.total_samples
        recorded = total / self._sample_rate
        while not self._interrupted() and total >= self._ready_samples(index):
            span = chunk_span(
                index,
                chunk_seconds=self._chunk_seconds,
                overlap_seconds=self._overlap_seconds,
            )
            held = self._process_chunk(span, held)
            index += 1

        if self._interrupted():
            # 処理済みのチャンクまでを出力して終える(担当範囲の上限は外す)
            self._write_segments(held)
            return

        tail = tail_span_after_stop(
            recorded,
            index,
            chunk_seconds=self._chunk_seconds,
            overlap_seconds=self._overlap_seconds,
            min_tail_seconds=self._min_tail_seconds,
        )
        if tail is None:
            self._write_segments(held)
        else:
            self._process_chunk(tail, held, is_last=True)

        with self._lock:
            self._progress.processed_seconds = min(
                self._progress.processed_seconds,
                recorded,
            )
            # 端数が MIN_TAIL 未満で捨てた場合も、表示上は追いついたことにする
            if recorded > 0 and self._progress.processed_seconds < recorded and tail is None:
                self._progress.processed_seconds = recorded

    def _ready_samples(self, index: int) -> int:
        return chunk_ready_samples(
            index,
            sample_rate=self._sample_rate,
            chunk_seconds=self._chunk_seconds,
            overlap_seconds=self._overlap_seconds,
        )

    def _transcribe_span(self, span: ChunkSpan) -> list[Segment] | None:
        """区間を推論する。推論に失敗したら、警告を出して None を返す。"""
        start = round(span.start * self._sample_rate)
        end = round(span.end * self._sample_rate)
        self._mark_consumed(end)
        end = min(end, self._buffer.total_samples)
        if end <= start:
            return []
        try:
            pcm = self._buffer.read(start, end)
            samples = pcm.astype(np.float32) / 32768.0
            return self._transcriber.transcribe(samples)
        except Exception as exc:
            self._warn(
                f"チャンク {span.index} ({span.start:.1f}-{span.end:.1f}秒) の"
                f"推論に失敗したためスキップします: {exc}"
            )
            return None

    def _process_chunk(
        self,
        span: ChunkSpan,
        held: list[AbsoluteSegment],
        *,
        is_last: bool = False,
    ) -> list[AbsoluteSegment]:
        """チャンクを推論し、確定した本文を出力する。

        担当範囲の上限より前の本文は、次のチャンクの有無によらず確定するので、すぐに出力する。
        上限以降の本文は、次のチャンクがなければ出力するものとして返す。
        推論が終わった時点で最終チャンクと分かれば、上限を外してまとめて出力する(空を返す)。
        推論に失敗した場合は、代わりがないので、直前のチャンクの保持分 `held` を出力する。
        """
        segments = self._transcribe_span(span)
        if segments is None:
            self._write_segments(held)
            segments = []
        is_last = is_last or self._is_last_chunk(span.index)
        bounds = ownership_bounds(
            span.index,
            is_last=is_last,
            chunk_seconds=self._chunk_seconds,
            overlap_seconds=self._overlap_seconds,
        )
        self._write_segments(self._owned_segments(segments, span.start, bounds))
        with self._lock:
            self._progress.processed_seconds = min(
                span.end,
                self._buffer.total_samples / self._sample_rate,
            )
        self._trim_after_chunk(span.index)
        self._maybe_warn_lag()
        if is_last:
            return []
        rest = OwnershipBounds(lo=bounds.hi, hi=float("inf"))
        return self._owned_segments(segments, span.start, rest)

    def _is_last_chunk(self, index: int) -> bool:
        """録音が終わっていて、チャンク index より後に処理するチャンクがないか。"""
        if not self._buffer.closed:
            return False
        total = self._buffer.total_samples
        if total >= self._ready_samples(index + 1):
            return False
        tail = tail_span_after_stop(
            total / self._sample_rate,
            index + 1,
            chunk_seconds=self._chunk_seconds,
            overlap_seconds=self._overlap_seconds,
            min_tail_seconds=self._min_tail_seconds,
        )
        return tail is None

    def _owned_segments(
        self,
        segments: list[Segment],
        chunk_start: float,
        bounds: OwnershipBounds,
    ) -> list[AbsoluteSegment]:
        parts = (owned_part(seg, chunk_start=chunk_start, bounds=bounds) for seg in segments)
        return [part for part in parts if part is not None]

    def _write_segments(self, segments: list[AbsoluteSegment]) -> None:
        for segment in segments:
            self._write_segment(segment)

    def _trim_after_chunk(self, index: int) -> None:
        next_start = (index + 1) * step_seconds(self._chunk_seconds, self._overlap_seconds)
        trim_at = round(next_start * self._sample_rate)
        total = self._buffer.total_samples
        if trim_at <= 0:
            return
        if trim_at > total:
            # 最終チャンク後など、保持分より先は trim しない
            return
        with contextlib.suppress(ValueError):
            self._buffer.trim_before(trim_at)

    def _maybe_warn_lag(self) -> None:
        with self._lock:
            lag = self._progress.recorded_seconds - self._progress.processed_seconds
        if self._lag_warn_seconds <= 0:
            return
        level = int(lag // self._lag_warn_seconds)
        if level > self._lag_warn_level and level > 0:
            self._lag_warn_level = level
            self._warn(
                f"文字起こしの遅れが約 {lag:.0f} 秒です"
                f"(閾値の {level} 倍: {self._lag_warn_seconds:.0f}秒)。"
                "音声は破棄しません。"
            )
