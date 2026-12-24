"""AudioSource プロトコル。"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class AudioSource(Protocol):
    """音声ブロックを供給する入力源。

    ブロックは float32・形状 (frames, channels)、値域はおおよそ [-1, 1]。
    `open` は反復の前に呼び、音声を取得できる状態にする。開けなければ例外を出す。
    呼ばずに反復した場合は、反復の開始時に開く。2回目以降と、`close` の後の呼び出しは何もしない。

    `close` は反復中に、反復しているスレッドか別のスレッドから呼ばれることがある。
    その場合は例外を出さずに新しい音声の取得を止め、取得済みで未読のブロックがあれば返してから、
    ブロック待ちを含めて反復を速やかに終わらせること。
    反復を始める前に `close` された場合も、例外を出さずに反復を終えること。
    """

    @property
    def sample_rate(self) -> int: ...

    @property
    def channels(self) -> int: ...

    def open(self) -> None: ...

    def __iter__(self) -> Iterator[NDArray[np.float32]]: ...

    def close(self) -> None: ...


class LoopbackSource(AudioSource, Protocol):
    """出力デバイスから取得する AudioSource。"""

    @property
    def device_label(self) -> str:
        """取得の対象のデバイス。録音の開始時に表示する。"""
        ...

    @property
    def warnings(self) -> tuple[str, ...]:
        """デバイスの選択についての警告。"""
        ...
