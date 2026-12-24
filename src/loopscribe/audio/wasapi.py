"""WASAPI ループバックによるシステム音声取得(Windows 専用)。

`pyaudiowpatch` の import はこのモジュール内でのみ行い、かつ遅延させる。
WSL では本モジュールを import しても依存欠落で落ちないようにする
(実際のデバイス操作時に ImportError / FatalStartupError になる)。
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rich.console import Console

from loopscribe.constants import (
    WASAPI_CLOSE_TIMEOUT_SECONDS,
    WASAPI_FRAMES_PER_BUFFER,
    WASAPI_QUEUE_POLL_SECONDS,
)
from loopscribe.errors import DeviceNotFoundError, FatalStartupError

# イテレータ終了用の番兵
_SENTINEL = object()


@dataclass(frozen=True)
class OutputDeviceInfo:
    """ループバック取得の対象になる出力デバイス。"""

    index: int
    name: str
    sample_rate: int
    channels: int
    is_default: bool
    loopback_index: int
    loopback_name: str
    loopback_sample_rate: int
    loopback_channels: int


def _import_pyaudio() -> Any:
    """pyaudiowpatch を遅延 import する。未導入なら FatalStartupError。"""
    try:
        import pyaudiowpatch as pyaudio
    except ImportError as exc:
        raise FatalStartupError(
            "pyaudiowpatch を import できません。"
            "Windows で `uv sync` / `uv tool install` 済みか確認してください。"
            f" ({exc})"
        ) from exc
    return pyaudio


def _wasapi_host_api(pyaudio_mod: Any, pa: Any) -> dict[str, Any]:
    try:
        return pa.get_host_api_info_by_type(pyaudio_mod.paWASAPI)
    except OSError as exc:
        raise FatalStartupError(
            "WASAPI が利用できません。Windows 上で実行しているか確認してください。"
        ) from exc


def _build_output_devices(pa: Any, pyaudio_mod: Any) -> list[OutputDeviceInfo]:
    """WASAPI 出力デバイスのうち、ループバック対応があるものを列挙する。"""
    wasapi_info = _wasapi_host_api(pyaudio_mod, pa)
    default_out = int(wasapi_info["defaultOutputDevice"])
    devices: list[OutputDeviceInfo] = []

    for device in pa.get_device_info_generator_by_host_api(host_api_type=pyaudio_mod.paWASAPI):
        if device.get("isLoopbackDevice"):
            continue
        if int(device.get("maxOutputChannels", 0)) < 1:
            continue
        try:
            loopback = pa.get_wasapi_loopback_analogue_by_dict(device)
        except (LookupError, ValueError):
            continue
        index = int(device["index"])
        devices.append(
            OutputDeviceInfo(
                index=index,
                name=str(device["name"]),
                sample_rate=int(device["defaultSampleRate"]),
                channels=int(device["maxOutputChannels"]),
                is_default=(index == default_out),
                loopback_index=int(loopback["index"]),
                loopback_name=str(loopback["name"]),
                loopback_sample_rate=int(loopback["defaultSampleRate"]),
                loopback_channels=int(loopback["maxInputChannels"]),
            )
        )
    return devices


def list_output_devices() -> list[OutputDeviceInfo]:
    """ループバック対象の出力デバイスを一覧する。"""
    pyaudio_mod = _import_pyaudio()
    with pyaudio_mod.PyAudio() as pa:
        devices = _build_output_devices(pa, pyaudio_mod)
    if not devices:
        raise DeviceNotFoundError("ループバック可能な出力デバイスが見つかりません。")
    return devices


def resolve_device(
    selector: str | None,
    devices: Sequence[OutputDeviceInfo],
) -> OutputDeviceInfo:
    """`--device` の指定(番号または名前の一部)を解決する。None なら既定デバイス。"""
    if not devices:
        raise DeviceNotFoundError("ループバック可能な出力デバイスが見つかりません。")

    if selector is None or selector.strip() == "":
        for device in devices:
            if device.is_default:
                return device
        # 既定フラグが無い場合は先頭を使う(異常系のフォールバック)
        return devices[0]

    text = selector.strip()
    if text.isdigit():
        index = int(text)
        matches = [d for d in devices if d.index == index or d.loopback_index == index]
        if not matches:
            raise DeviceNotFoundError(f"デバイス番号 {index} は見つかりません。")
        return matches[0]

    needle = text.casefold()
    matches = [
        d for d in devices if needle in d.name.casefold() or needle in d.loopback_name.casefold()
    ]
    if not matches:
        raise DeviceNotFoundError(f"名前に '{selector}' を含むデバイスが見つかりません。")
    if len(matches) > 1:
        listed = ", ".join(f"[{d.index}] {d.name}" for d in matches)
        raise DeviceNotFoundError(
            f"名前に '{selector}' を含むデバイスが複数あります: {listed}。番号で指定してください。"
        )
    return matches[0]


def _selection_warnings(
    selector: str | None,
    devices: Sequence[OutputDeviceInfo],
    selected: OutputDeviceInfo,
) -> tuple[str, ...]:
    """`resolve_device` の結果が、指定や既定と違うかもしれない場合の警告文を作る。"""
    warnings: list[str] = []
    if (selector is None or selector.strip() == "") and not selected.is_default:
        warnings.append(
            "既定の出力デバイスが見つからないため、"
            f"先頭の [{selected.index}] {selected.name} を使います。"
        )
    # ループバックは名前で対応付けるので、同名のデバイスは同じループバックになる。
    # 一覧の順序での対応付けは、正しい保証がないのでしない
    others = [
        d
        for d in devices
        if d.index != selected.index
        and (d.name == selected.name or d.loopback_index == selected.loopback_index)
    ]
    if others:
        listed = ", ".join(f"[{d.index}] {d.name}" for d in others)
        warnings.append(
            f"[{selected.index}] {selected.name} は、{listed} と区別できません。"
            "対象と違うデバイスを録音する可能性があります。"
        )
    return tuple(warnings)


def print_device_list(
    devices: Sequence[OutputDeviceInfo],
    *,
    console: Console,
) -> None:
    """デバイス一覧を rich.Console に表示する。"""
    if not devices:
        console.print("ループバック可能な出力デバイスはありません。")
        return
    console.print("出力デバイス(ループバック対象):")
    for device in devices:
        mark = "*" if device.is_default else " "
        # デバイス名の角括弧などを、書式として解釈させない
        console.print(
            f"  {mark} [{device.index:>3}] {device.name}"
            f"  {device.sample_rate}Hz  {device.channels}ch"
            f"  (loopback [{device.loopback_index}])",
            markup=False,
            emoji=False,
            soft_wrap=True,
        )
    console.print("  (* = 既定の出力デバイス。--device には番号または名前の一部を指定)")


def open_loopback_source(
    device: str | None = None,
    *,
    frames_per_buffer: int = WASAPI_FRAMES_PER_BUFFER,
) -> WasapiLoopbackSource:
    """`--device` 指定を解決し、ループバック用 AudioSource を返す。

    ストリームはここでは開かず、`open` で開く(モデル読み込み中に録音しないため)。
    """
    devices = list_output_devices()
    info = resolve_device(device, devices)
    return WasapiLoopbackSource(
        info,
        frames_per_buffer=frames_per_buffer,
        warnings=_selection_warnings(device, devices, info),
        # 指定が無く既定を選んだ場合だけ、開く直前にも既定のままかを確かめる
        require_default=(device is None or device.strip() == "") and info.is_default,
    )


class WasapiLoopbackSource:
    """WASAPI ループバックをブロック供給する AudioSource。

    コールバックは `queue.SimpleQueue` に生バイトを積むだけにし、
    float32 への変換は capture スレッド側(`__iter__`)で行う。
    """

    def __init__(
        self,
        device: OutputDeviceInfo,
        *,
        frames_per_buffer: int = WASAPI_FRAMES_PER_BUFFER,
        queue_poll_seconds: float = WASAPI_QUEUE_POLL_SECONDS,
        close_timeout_seconds: float = WASAPI_CLOSE_TIMEOUT_SECONDS,
        warnings: tuple[str, ...] = (),
        require_default: bool = False,
    ) -> None:
        if frames_per_buffer <= 0:
            raise ValueError("frames_per_buffer は 1 以上であること")
        if queue_poll_seconds <= 0:
            raise ValueError("queue_poll_seconds は正の数であること")
        if device.loopback_channels < 1:
            raise DeviceNotFoundError(
                f"ループバックデバイスのチャンネル数が不正です: {device.loopback_name}"
            )
        self._device = device
        self._warnings = warnings
        self._require_default = require_default
        self._frames_per_buffer = frames_per_buffer
        self._queue_poll_seconds = queue_poll_seconds
        self._close_timeout_seconds = close_timeout_seconds
        self._sample_rate = device.loopback_sample_rate
        self._channels = device.loopback_channels
        self._queue: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._closed = False
        self._closed_at = 0.0
        # `_closed` の変更と、それを前提にする処理(ストリームの登録と状態の確認)を排他にする
        self._close_lock = threading.Lock()
        # close() が後始末を終えて番兵を積んだら立てる
        self._close_done = threading.Event()
        self._pyaudio_mod: Any | None = None
        self._pa: Any | None = None
        self._stream: Any | None = None
        self._started = False

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def device(self) -> OutputDeviceInfo:
        return self._device

    @property
    def device_label(self) -> str:
        return f"[{self._device.index}] {self._device.name}"

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._warnings

    def __iter__(self) -> Iterator[NDArray[np.float32]]:
        self.open()
        while True:
            try:
                item = self._queue.get(timeout=self._queue_poll_seconds)
            except queue.Empty:
                # close() の途中なら、番兵が届くまで待つ(直前に積まれたブロックを落とさない)
                # 後始末が固まった場合は打ち切り、取得済みの音声の処理に進めるようにする
                # 先に close の完了を確認してから、キューが空かを見る
                # (逆の順だと、2つの確認の間に close() が終わった場合に、直前のブロックが落ちる)
                if (self._close_done.is_set() or self._close_timed_out()) and self._queue.empty():
                    break
                try:
                    self._raise_if_stream_failed()
                except RuntimeError:
                    # 停止を確認するまでの間に届いたブロックは、読み切ってから失敗にする
                    if self._queue.empty():
                        raise
                continue

            if item is _SENTINEL:
                break
            if not isinstance(item, (bytes, bytearray)):
                continue
            if not item:
                continue
            yield self._bytes_to_block(bytes(item))

    def _close_timed_out(self) -> bool:
        with self._close_lock:
            return (
                self._closed and time.monotonic() - self._closed_at >= self._close_timeout_seconds
            )

    def _raise_if_stream_failed(self) -> None:
        """close() していないのにストリームが止まっていたら RuntimeError。"""
        # 確認の途中で close() がストリームを止めると、切断と取り違えるので排他にする
        with self._close_lock:
            if self._closed:
                return
            if self._stream is not None and not self._stream.is_active():
                raise RuntimeError("音声ストリームが停止しました(デバイス切断の可能性)")

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed_at = time.monotonic()
            self._closed = True
        self._release(self._stream, self._pa)
        self._stream = None
        self._pa = None
        self._queue.put(_SENTINEL)
        self._close_done.set()

    @staticmethod
    def _release(stream: Any | None, pa: Any | None) -> None:
        if stream is not None:
            with contextlib.suppress(Exception):
                if stream.is_active():
                    stream.stop_stream()
            with contextlib.suppress(Exception):
                stream.close()
        if pa is not None:
            with contextlib.suppress(Exception):
                pa.terminate()

    def open(self) -> None:
        """ストリームを開いて取得を始める。開けなければ FatalStartupError。

        反復を始めるまでに取得した音声は、キューに積んでおく。
        開く処理は別スレッドで行い、呼び出し元は短い間隔で待つ(開く処理が固まっても、
        Ctrl+C を受け付けられるようにするため)。
        """
        if self._started or self._closed:
            return
        done = threading.Event()
        errors: list[BaseException] = []

        def _run() -> None:
            try:
                self._open_stream()
            except BaseException as exc:
                errors.append(exc)
                return
            finally:
                done.set()
            # ストリームを開いたスレッド(COM を初期化したスレッド)は、close まで残す
            self._close_done.wait()

        threading.Thread(target=_run, name="wasapi-open", daemon=True).start()
        while not done.wait(timeout=self._queue_poll_seconds):
            pass
        if errors:
            raise errors[0]

    def _open_stream(self) -> None:
        pyaudio_mod = _import_pyaudio()
        self._pyaudio_mod = pyaudio_mod
        pa = None
        try:
            pa = pyaudio_mod.PyAudio()
            self._check_device_unchanged(pa)
            if self._require_default:
                self._check_default_unchanged(pyaudio_mod, pa)
            stream = pa.open(
                format=pyaudio_mod.paInt16,
                channels=self._channels,
                rate=self._sample_rate,
                frames_per_buffer=self._frames_per_buffer,
                input=True,
                input_device_index=self._device.loopback_index,
                stream_callback=self._callback,
            )
        except FatalStartupError:
            self._release(None, pa)
            raise
        except Exception as exc:
            self._release(None, pa)
            raise FatalStartupError(
                f"ループバックストリームを開けませんでした"
                f"([{self._device.loopback_index}] {self._device.loopback_name}): {exc}"
            ) from exc
        # 開いている間に close() された場合、close() はこのストリームを知らないので、ここで閉じる。
        # 開く処理はロックの外で行い、close() を呼ぶスレッドを待たせない
        with self._close_lock:
            if not self._closed:
                self._pa = pa
                self._stream = stream
                self._started = True
                return
        self._release(stream, pa)

    def _check_device_unchanged(self, pa: Any) -> None:
        """開く番号のデバイスが、選んだときと同じ名前かを確かめる。違えば FatalStartupError。

        番号はモデルの読み込み前に決めるので、その間の機器の抜き差しでずれることがある。
        """
        index = self._device.loopback_index
        expected = self._device.loopback_name
        try:
            actual = str(pa.get_device_info_by_index(index)["name"])
        except OSError as exc:
            raise FatalStartupError(
                f"{self.device_label} のループバックの番号 {index}({expected})が見つかりません。"
                f"機器の構成が変わった可能性があります: {exc}"
            ) from exc
        if actual != expected:
            raise FatalStartupError(
                f"{self.device_label} のループバックの番号 {index} が、"
                f"{expected} から {actual} に変わっています。"
                "機器の構成が変わった可能性があります。"
            )

    def _check_default_unchanged(self, pyaudio_mod: Any, pa: Any) -> None:
        """既定の出力デバイスが、選んだときのままかを確かめる。違えば FatalStartupError。

        番号はずれることがあるので、名前で比べる。
        """
        index = int(_wasapi_host_api(pyaudio_mod, pa)["defaultOutputDevice"])
        try:
            actual = str(pa.get_device_info_by_index(index)["name"])
        except OSError as exc:
            raise FatalStartupError(
                f"既定の出力デバイスが {self.device_label} ではなくなりました。"
                f"もう一度実行してください: {exc}"
            ) from exc
        if actual != self._device.name:
            raise FatalStartupError(
                f"既定の出力デバイスが {self.device_label} から {actual} に変わっています。"
                "もう一度実行してください。"
            )

    def _callback(
        self,
        in_data: bytes | None,
        _frame_count: int,
        _time_info: object,
        _status: int,
    ) -> tuple[None, int]:
        pyaudio_mod = self._pyaudio_mod
        if pyaudio_mod is None:
            return (None, 1)  # paComplete 相当のフォールバック
        if self._closed:
            return (None, pyaudio_mod.paComplete)
        # WASAPI は _status が常に0で、欠落を検出できない(Issue #86)。切断は is_active で検知する。
        if in_data:
            self._queue.put(in_data)
        return (None, pyaudio_mod.paContinue)

    def _bytes_to_block(self, raw: bytes) -> NDArray[np.float32]:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        samples /= 32768.0
        frames = samples.size // self._channels
        if frames * self._channels != samples.size:
            raise RuntimeError("ループバック音声のフレーム境界が不正です")
        return samples.reshape(frames, self._channels)
