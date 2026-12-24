"""WAV ファイル入力(`transcribe` とテストで使う)。"""

from __future__ import annotations

import threading
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# 長さが確定しないまま書かれた wav(パイプへの出力など)の、data チャンクのサイズの仮の値
_UNKNOWN_DATA_SIZE = 0xFFFFFFFF


class WavFileSource:
    """PCM WAV をブロック単位で読む AudioSource。

    16bit PCM を想定する。stdlib の wave のみを使い、追加依存を増やさない。
    """

    def __init__(
        self,
        path: Path | str,
        *,
        block_frames: int = 1024,
    ) -> None:
        if block_frames <= 0:
            raise ValueError("block_frames は 1 以上であること")
        self._path = Path(path)
        self._block_frames = block_frames
        # インスタンス寿命まで開いたままにする(イテレータと close で管理)
        self._wf = wave.open(str(self._path), "rb")  # noqa: SIM115
        try:
            if self._wf.getsampwidth() != 2:
                raise ValueError(f"16bit PCM WAV のみ対応(sampwidth={self._wf.getsampwidth()})")
            if self._wf.getcomptype() != "NONE":
                raise ValueError(f"非圧縮 PCM のみ対応(comptype={self._wf.getcomptype()})")
            self._sample_rate = self._wf.getframerate()
            self._channels = self._wf.getnchannels()
            self._nframes = self._wf.getnframes()
            if self._sample_rate <= 0 or self._channels <= 0:
                raise ValueError("不正な WAV ヘッダです")
        except Exception:
            self._wf.close()
            raise
        self._short_read_seconds: float | None = None
        self._closed = False
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def duration_seconds(self) -> float:
        """ヘッダから求めた音声長(秒)。"""
        return self._nframes / self._sample_rate

    @property
    def short_read_seconds(self) -> float | None:
        """ファイルの終わりまで読んで、ヘッダの長さより短かった場合の、読めた長さ(秒)。

        途中で切れた wav で起きる。それ以外(読み終えていない場合を含む)は None。
        ヘッダの長さが仮の値の場合は、欠けたかを判断できないので None。
        """
        return self._short_read_seconds

    def open(self) -> None:
        """ファイルは生成時に開いているので、何もしない。"""

    def __iter__(self) -> Iterator[NDArray[np.float32]]:
        frame_bytes = 2 * self._channels
        read_frames = 0
        while True:
            with self._lock:
                if self._closed:
                    break
                raw = self._wf.readframes(self._block_frames)
            # 途中で切れた wav は末尾が半端になることがあるので、完全なフレームだけを使う
            raw = raw[: len(raw) - len(raw) % frame_bytes]
            if not raw:
                length_known = self._nframes != _UNKNOWN_DATA_SIZE // frame_bytes
                if length_known and read_frames < self._nframes:
                    self._short_read_seconds = read_frames / self._sample_rate
                break
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            samples /= 32768.0
            frames = samples.size // self._channels
            read_frames += frames
            yield samples.reshape(frames, self._channels)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._wf.close()
