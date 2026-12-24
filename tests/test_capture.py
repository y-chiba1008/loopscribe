"""capture の単体テスト。"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import numpy as np
import pytest
from numpy.typing import NDArray

from loopscribe.audio.wasapi import OutputDeviceInfo, WasapiLoopbackSource
from loopscribe.capture import AudioCapture


class _ListSource:
    def __init__(self, blocks: list[np.ndarray], *, sample_rate: int = 16_000, fail: bool = False):
        self.sample_rate = sample_rate
        self.channels = blocks[0].shape[1] if blocks else 1
        self._blocks = blocks
        self._fail = fail
        self.closed = 0

    def open(self) -> None:
        pass

    def __iter__(self):
        yield from self._blocks
        if self._fail:
            raise OSError("device lost")

    def close(self) -> None:
        self.closed += 1


def _run(capture: AudioCapture) -> None:
    capture.start()
    capture.join(timeout=5.0)
    assert not capture.is_alive()


def test_capture_converts_to_mono_16k_and_finishes() -> None:
    received: list[NDArray[np.int16]] = []
    finished: list[bool] = []
    source = _ListSource(
        [np.zeros((4_800, 2), dtype=np.float32) for _ in range(10)], sample_rate=48_000
    )
    capture = AudioCapture(
        source,
        received.append,
        stop_event=threading.Event(),
        on_warning=lambda _m: None,
        on_finish=lambda: finished.append(True),
    )
    _run(capture)
    total = sum(s.size for s in received)
    assert abs(total - 16_000) <= 10
    assert all(s.dtype == np.int16 and s.ndim == 1 for s in received)
    assert finished == [True]
    assert source.closed >= 1
    assert capture.failed is False


def test_capture_failure_warns_and_sets_stop() -> None:
    warnings: list[str] = []
    stop = threading.Event()
    finished: list[bool] = []
    source = _ListSource([np.zeros((1_600, 1), dtype=np.float32)], fail=True)
    capture = AudioCapture(
        source,
        lambda _s: None,
        stop_event=stop,
        on_warning=warnings.append,
        on_finish=lambda: finished.append(True),
    )
    _run(capture)
    assert capture.failed is True
    assert stop.is_set()
    assert any("device lost" in w for w in warnings)
    assert finished == [True]


def test_close_source_if_stopped_closes_once() -> None:
    stop = threading.Event()
    source = _ListSource([])
    capture = AudioCapture(source, lambda _s: None, stop_event=stop, on_warning=lambda _m: None)
    capture.close_source_if_stopped()
    assert source.closed == 0
    stop.set()
    capture.close_source_if_stopped()
    capture.close_source_if_stopped()
    assert source.closed == 1


def _backlogged_wasapi_source(n_blocks: int) -> WasapiLoopbackSource:
    """取得済みで未読のブロックがキューに溜まった状態の WASAPI ソース(実デバイスは使わない)。"""
    info = OutputDeviceInfo(
        index=1,
        name="Speakers",
        sample_rate=16_000,
        channels=1,
        is_default=True,
        loopback_index=101,
        loopback_name="Speakers [Loopback]",
        loopback_sample_rate=16_000,
        loopback_channels=1,
    )
    source = WasapiLoopbackSource(info, queue_poll_seconds=0.05)
    source.open = lambda: None  # type: ignore[method-assign]
    source._stream = MagicMock()
    for _ in range(n_blocks):
        source._queue.put(np.zeros(160, dtype="<i2").tobytes())
    return source


@pytest.mark.parametrize("closed_by_main", [False, True])
def test_stop_reads_all_acquired_blocks(closed_by_main: bool) -> None:
    """停止の時点でキューに溜まっていた音声は、捨てずに最後まで読む。"""
    stop = threading.Event()
    source = _backlogged_wasapi_source(50)
    received: list[NDArray[np.int16]] = []
    capture = AudioCapture(source, received.append, stop_event=stop, on_warning=pytest.fail)
    stop.set()
    if closed_by_main:
        capture.close_source_if_stopped()
    _run(capture)
    assert sum(s.size for s in received) == 50 * 160
    assert capture.failed is False


def test_stop_stops_acquiring() -> None:
    """停止の後は、取得を止める(音声が届き続けても、反復が終わる)。"""
    stop = threading.Event()
    source = _backlogged_wasapi_source(1)
    source._pyaudio_mod = MagicMock()
    received: list[NDArray[np.int16]] = []

    def on_samples(samples: NDArray[np.int16]) -> None:
        received.append(samples)
        # 読むたびに次のブロックが届く(再生中の音声)
        source._callback(np.zeros(160, dtype="<i2").tobytes(), 160, None, 0)
        if len(received) == 3:
            stop.set()

    capture = AudioCapture(source, on_samples, stop_event=stop, on_warning=pytest.fail)
    _run(capture)
    # 停止の時点で取得済みだった1ブロックまで読んで終わる
    assert sum(s.size for s in received) == 4 * 160


def test_capture_failure_flushes_resampler() -> None:
    """取得が失敗しても、リサンプラに残った音声を渡す。"""
    blocks = [np.zeros((4_800, 2), dtype=np.float32) for _ in range(10)]
    totals: list[int] = []
    for fail in (False, True):
        received: list[NDArray[np.int16]] = []
        source = _ListSource(blocks, sample_rate=48_000, fail=fail)
        capture = AudioCapture(
            source, received.append, stop_event=threading.Event(), on_warning=lambda _m: None
        )
        _run(capture)
        totals.append(sum(s.size for s in received))
    assert totals[1] == totals[0]


def test_capture_converter_failure_finishes() -> None:
    """変換の準備に失敗しても、`on_finish` を呼んで終わる(後段を待たせ続けない)。"""
    warnings: list[str] = []
    stop = threading.Event()
    finished: list[bool] = []
    source = _ListSource([])
    source.channels = 0
    capture = AudioCapture(
        source,
        lambda _s: None,
        stop_event=stop,
        on_warning=warnings.append,
        on_finish=lambda: finished.append(True),
    )
    _run(capture)
    assert capture.failed is True
    assert stop.is_set()
    assert len(warnings) == 1
    assert finished == [True]
    assert source.closed >= 1


class _OverflowSource(_ListSource):
    """ブロックを返すたびに、オーバーフローが1回増えるソース。"""

    overflow_count = 0

    def __iter__(self):
        for block in super().__iter__():
            self.overflow_count += 1
            yield block


@pytest.mark.parametrize("fail", [False, True])
def test_capture_limits_overflow_warnings(fail: bool) -> None:
    """最初の1回と、終了時の累計だけを警告する。"""
    warnings: list[str] = []
    source = _OverflowSource([np.zeros((160, 1), dtype=np.float32)] * 5, fail=fail)
    capture = AudioCapture(
        source,
        lambda _s: None,
        stop_event=threading.Event(),
        on_warning=warnings.append,
        overflow_warn_interval_seconds=3600.0,
    )
    _run(capture)
    overflow = [w for w in warnings if "欠けた" in w]
    assert len(overflow) == 2
    assert "累計 1 回" in overflow[0]
    assert "累計 5 回" in overflow[1]
    assert capture.failed is fail
