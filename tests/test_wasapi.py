"""wasapi の単体テスト(実デバイスは使わず、解決ロジックとモックで検証)。"""

from __future__ import annotations

import _thread
import threading
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from rich.console import Console

from loopscribe.audio.wasapi import (
    OutputDeviceInfo,
    WasapiLoopbackSource,
    open_loopback_source,
    print_device_list,
    resolve_device,
)
from loopscribe.errors import DeviceNotFoundError, FatalStartupError


def _device(
    *,
    index: int,
    name: str,
    is_default: bool = False,
    loopback_index: int | None = None,
) -> OutputDeviceInfo:
    lb = index + 100 if loopback_index is None else loopback_index
    return OutputDeviceInfo(
        index=index,
        name=name,
        sample_rate=48_000,
        channels=2,
        is_default=is_default,
        loopback_index=lb,
        loopback_name=f"{name} [Loopback]",
        loopback_sample_rate=48_000,
        loopback_channels=2,
    )


def test_resolve_default_device() -> None:
    devices = [
        _device(index=1, name="Headphones"),
        _device(index=5, name="Speakers", is_default=True),
    ]
    assert resolve_device(None, devices).index == 5
    assert resolve_device("", devices).index == 5


def test_resolve_by_index_and_loopback_index() -> None:
    devices = [_device(index=5, name="Speakers", loopback_index=15)]
    assert resolve_device("5", devices).index == 5
    assert resolve_device("15", devices).index == 5


def test_resolve_by_name_substring() -> None:
    devices = [
        _device(index=1, name="Headphones (USB)"),
        _device(index=5, name="Speakers (Realtek)", is_default=True),
    ]
    assert resolve_device("realtek", devices).index == 5
    assert resolve_device("Head", devices).index == 1


def test_resolve_ambiguous_name_raises() -> None:
    devices = [
        _device(index=1, name="USB Speakers A"),
        _device(index=2, name="USB Speakers B"),
    ]
    with pytest.raises(DeviceNotFoundError, match="複数"):
        resolve_device("USB", devices)


def test_resolve_missing_raises() -> None:
    devices = [_device(index=5, name="Speakers", is_default=True)]
    with pytest.raises(DeviceNotFoundError, match="99"):
        resolve_device("99", devices)
    with pytest.raises(DeviceNotFoundError, match="HDMI"):
        resolve_device("HDMI", devices)
    with pytest.raises(DeviceNotFoundError, match="見つかりません"):
        resolve_device(None, [])


def test_print_device_list_marks_default() -> None:
    console = Console(record=True, width=120)
    devices = [
        _device(index=1, name="Headphones"),
        _device(index=5, name="Speakers", is_default=True),
    ]
    print_device_list(devices, console=console)
    text = console.export_text()
    assert "[  5] Speakers" in text
    assert "*" in text
    assert "loopback [105]" in text


def test_bytes_to_block_shape() -> None:
    info = _device(index=5, name="Speakers", is_default=True)
    source = WasapiLoopbackSource(info)
    # 2ch × 2 frames の int16 little-endian
    raw = np.array([1000, -1000, 2000, -2000], dtype="<i2").tobytes()
    block = source._bytes_to_block(raw)
    assert block.shape == (2, 2)
    assert block.dtype == np.float32
    assert abs(block[0, 0] - 1000 / 32768.0) < 1e-6


def test_wasapi_source_iterates_queued_blocks() -> None:
    from loopscribe.audio import wasapi as wasapi_mod

    info = _device(index=5, name="Speakers", is_default=True)
    source = WasapiLoopbackSource(info, queue_poll_seconds=0.05)
    source.open = lambda: None  # type: ignore[method-assign]
    source._started = True
    source._stream = MagicMock(is_active=MagicMock(return_value=True))

    pcm = np.array([1000, -1000], dtype="<i2").tobytes()
    source._queue.put(pcm)
    source._queue.put(wasapi_mod._SENTINEL)

    blocks = list(source)
    assert len(blocks) == 1
    assert blocks[0].shape == (1, 2)


def test_wasapi_source_close_from_other_thread_ends_silent_iteration() -> None:
    """無音でキューが空のままでも、別スレッドからの close で反復が終わる。"""
    info = _device(index=5, name="Speakers", is_default=True)
    source = WasapiLoopbackSource(info, queue_poll_seconds=0.05)
    source.open = lambda: None  # type: ignore[method-assign]
    source._started = True
    source._stream = MagicMock(is_active=MagicMock(return_value=True))

    blocks: list[np.ndarray] = []
    reader = threading.Thread(target=lambda: blocks.extend(source), daemon=True)
    reader.start()
    time.sleep(0.2)
    assert reader.is_alive()

    source.close()
    reader.join(timeout=2.0)
    assert not reader.is_alive()
    assert blocks == []


def test_wasapi_source_raises_when_stream_stops() -> None:
    info = _device(index=5, name="Speakers", is_default=True)
    source = WasapiLoopbackSource(info, queue_poll_seconds=0.05)
    source.open = lambda: None  # type: ignore[method-assign]
    source._started = True
    source._stream = MagicMock(is_active=MagicMock(return_value=False))

    with pytest.raises(RuntimeError, match="ストリームが停止"):
        next(iter(source))


def test_list_output_devices_builds_from_pyaudio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speakers = {
        "index": 5,
        "name": "Speakers",
        "defaultSampleRate": 48000.0,
        "maxOutputChannels": 2,
        "maxInputChannels": 0,
        "isLoopbackDevice": False,
    }
    loopback: dict[str, object] = {
        "index": 15,
        "name": "Speakers [Loopback]",
        "defaultSampleRate": 48000.0,
        "maxInputChannels": 2,
        "isLoopbackDevice": True,
    }
    no_loopback = {
        "index": 7,
        "name": "HDMI",
        "defaultSampleRate": 48000.0,
        "maxOutputChannels": 2,
        "maxInputChannels": 0,
        "isLoopbackDevice": False,
    }

    class FakePa:
        def __enter__(self) -> FakePa:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get_host_api_info_by_type(self, _t: object) -> dict[str, int]:
            return {"defaultOutputDevice": 5}

        def get_device_info_generator_by_host_api(self, **_kwargs: object):
            yield speakers
            yield no_loopback
            yield loopback

        def get_wasapi_loopback_analogue_by_dict(
            self,
            info: dict[str, object],
        ) -> dict[str, object]:
            if info["name"] == "Speakers":
                return loopback
            raise LookupError("none")

    fake_mod = type(
        "M",
        (),
        {"paWASAPI": 13, "PyAudio": staticmethod(lambda: FakePa())},
    )()
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: fake_mod)

    from loopscribe.audio.wasapi import list_output_devices

    devices = list_output_devices()
    assert len(devices) == 1
    assert devices[0].index == 5
    assert devices[0].is_default is True
    assert devices[0].loopback_index == 15


def test_open_loopback_source_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    devices = [
        _device(index=1, name="Headphones"),
        _device(index=5, name="Speakers", is_default=True),
    ]
    monkeypatch.setattr(
        "loopscribe.audio.wasapi.list_output_devices",
        lambda: devices,
    )
    source = open_loopback_source("Speakers")
    assert isinstance(source, WasapiLoopbackSource)
    assert source.device.index == 5
    assert source.sample_rate == 48_000
    assert source.channels == 2


def test_import_pyaudio_wraps_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyaudiowpatch":
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    from loopscribe.audio.wasapi import _import_pyaudio

    with pytest.raises(FatalStartupError, match="pyaudiowpatch"):
        _import_pyaudio()


def test_print_device_list_keeps_brackets_in_name() -> None:
    console = Console(record=True, width=120)
    print_device_list([_device(index=1, name="Mic [usb] [/] :smile:")], console=console)
    assert "Mic [usb] [/] :smile:" in console.export_text()


def _fake_pyaudio(on_open: Any = None) -> tuple[MagicMock, MagicMock, MagicMock]:
    """pyaudiowpatch の代わりのモジュールと、その PyAudio とストリーム。"""
    stream = MagicMock(is_active=MagicMock(return_value=True))
    pa = MagicMock()
    pa.get_device_info_by_index.return_value = {"name": "Speakers [Loopback]"}

    def _open(**_kwargs: object) -> MagicMock:
        if on_open is not None:
            on_open()
        return stream

    pa.open.side_effect = _open
    module = MagicMock()
    module.PyAudio.return_value = pa
    return module, pa, stream


def test_wasapi_source_closed_before_iteration_ends_without_opening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _pa, _stream = _fake_pyaudio()
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.05)

    source.close()

    assert list(source) == []
    module.PyAudio.assert_not_called()


def test_wasapi_source_closed_while_opening_releases_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.05)
    module, pa, stream = _fake_pyaudio(on_open=source.close)
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)

    assert list(source) == []
    stream.close.assert_called_once()
    pa.terminate.assert_called_once()


def test_wasapi_source_close_during_poll_timeout_is_not_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """キュー待ちがタイムアウトした直後に close されても、切断とみなさない。"""
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.01)
    module, _pa, stream = _fake_pyaudio()
    stream.is_active.return_value = False
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    original = source._raise_if_stream_failed

    def _close_then_check() -> None:
        source.close()
        original()

    monkeypatch.setattr(source, "_raise_if_stream_failed", _close_then_check)

    assert list(source) == []


def test_wasapi_source_close_waits_for_failure_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """切断の確認の途中で別スレッドが close しても、ストリームは確認の後で止める。"""
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.01)
    module, _pa, stream = _fake_pyaudio()
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    closer = threading.Thread(target=source.close, daemon=True)
    stopped = threading.Event()
    stream.stop_stream.side_effect = stopped.set

    def _is_active() -> bool:
        # close() の中(stop_stream の前の確認)から呼ばれた場合は、そのまま返す
        if threading.current_thread() is not closer and closer.ident is None:
            closer.start()
            assert not stopped.wait(timeout=0.2)
        return True

    stream.is_active.side_effect = _is_active

    assert list(source) == []
    closer.join(timeout=2.0)
    assert stopped.is_set()


def test_wasapi_source_ends_iteration_when_close_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    """stop_stream が戻らなくても、反復は終わる。"""
    source = WasapiLoopbackSource(
        _device(index=5, name="Speakers"), queue_poll_seconds=0.01, close_timeout_seconds=0.1
    )
    module, _pa, stream = _fake_pyaudio()
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    release = threading.Event()
    stream.stop_stream.side_effect = lambda: release.wait(timeout=10.0)
    reader = threading.Thread(target=lambda: list(source), daemon=True)
    reader.start()
    time.sleep(0.05)
    closer = threading.Thread(target=source.close, daemon=True)
    closer.start()

    reader.join(timeout=2.0)
    ended = not reader.is_alive()
    release.set()
    closer.join(timeout=2.0)
    assert ended


def test_wasapi_source_open_failure_raises_and_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    module, pa, _stream = _fake_pyaudio()
    pa.open.side_effect = OSError("device in use")
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"))

    with pytest.raises(FatalStartupError, match="device in use"):
        source.open()
    pa.terminate.assert_called_once()


def test_wasapi_source_open_wraps_pyaudio_init_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    module, _pa, _stream = _fake_pyaudio()
    module.PyAudio.side_effect = OSError("init failed")
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"))

    with pytest.raises(FatalStartupError, match="init failed"):
        source.open()


def test_wasapi_source_keeps_blocks_captured_before_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, pa, _stream = _fake_pyaudio()
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.05)

    source.open()
    callback = pa.open.call_args.kwargs["stream_callback"]
    callback(np.array([1000, -1000], dtype="<i2").tobytes(), 1, None, 0)
    source.close()

    assert [block.shape for block in source] == [(1, 2)]
    pa.open.assert_called_once()


def test_wasapi_source_open_can_be_interrupted_while_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pa.open が戻らなくても、Ctrl+C で open を抜けられる。後で開けたストリームは閉じる。"""
    release = threading.Event()

    def _block() -> None:
        _thread.interrupt_main()
        release.wait(timeout=10.0)

    module, pa, stream = _fake_pyaudio(on_open=_block)
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.01)

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        source.open()
    assert time.monotonic() - started < 5.0

    source.close()
    release.set()
    deadline = time.monotonic() + 2.0
    while not pa.terminate.called and time.monotonic() < deadline:
        time.sleep(0.01)
    stream.close.assert_called_once()
    pa.terminate.assert_called_once()


def test_wasapi_source_opening_thread_lives_until_close(monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[threading.Thread] = []
    module, _pa, _stream = _fake_pyaudio(on_open=lambda: threads.append(threading.current_thread()))
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.01)

    source.open()
    assert threads[0] is not threading.current_thread()
    assert threads[0].is_alive()

    source.close()
    threads[0].join(timeout=2.0)
    assert not threads[0].is_alive()


def test_wasapi_source_keeps_block_when_close_runs_during_empty_check() -> None:
    """キューが空かの確認と同時に close() が走っても、直前のブロックを落とさない。"""
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.01)
    source.open = lambda: None  # type: ignore[method-assign]
    source._stream = MagicMock(is_active=MagicMock(return_value=True))
    pcm = np.array([1000, -1000], dtype="<i2").tobytes()
    injected: list[bool] = []

    def then_close(check: Callable[[], bool]) -> Callable[[], bool]:
        """終了判定の最初の確認の直後に、最後のブロックが届いて close() が終わる。"""

        def _check() -> bool:
            result = check()
            if not injected:
                injected.append(True)
                source._queue.put(pcm)
                source.close()
            return result

        return _check

    inner = source._queue
    source._queue = MagicMock(
        get=inner.get, put=inner.put, empty=MagicMock(side_effect=then_close(inner.empty))
    )
    source._close_done.is_set = then_close(source._close_done.is_set)  # type: ignore[method-assign]

    blocks = list(source)

    assert len(blocks) == 1


def test_wasapi_source_yields_block_arriving_just_before_stream_stops() -> None:
    """切断の直前に届いたブロックを返してから、失敗にする。"""
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"), queue_poll_seconds=0.01)
    source.open = lambda: None  # type: ignore[method-assign]
    pcm = np.array([1000, -1000], dtype="<i2").tobytes()
    checks: list[bool] = []

    def is_active() -> bool:
        # キューの待ちがタイムアウトした後、停止の確認の直前にブロックが届く
        if not checks:
            source._queue.put(pcm)
        checks.append(True)
        return False

    source._stream = MagicMock(is_active=is_active)

    blocks: list[np.ndarray] = []
    with pytest.raises(RuntimeError, match="停止"):
        blocks.extend(source)

    assert len(blocks) == 1


@pytest.mark.parametrize("selector", [None, "7", "107"])
def test_open_loopback_source_warns_same_name_devices(
    monkeypatch: pytest.MonkeyPatch, selector: str | None
) -> None:
    # 同名の2台は、どちらも1台目のループバックに対応付く
    devices = [
        _device(index=5, name="Speakers", loopback_index=107),
        _device(index=7, name="Speakers", loopback_index=107, is_default=True),
    ]
    monkeypatch.setattr("loopscribe.audio.wasapi.list_output_devices", lambda: devices)

    source = open_loopback_source(selector)

    assert len(source.warnings) == 1
    assert "区別できません" in source.warnings[0]


def test_open_loopback_source_warns_fallback_to_first_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    devices = [_device(index=1, name="Headphones"), _device(index=5, name="Speakers")]
    monkeypatch.setattr("loopscribe.audio.wasapi.list_output_devices", lambda: devices)

    source = open_loopback_source(None)

    assert source.device_label == "[1] Headphones"
    assert len(source.warnings) == 1
    assert "既定の出力デバイスが見つからない" in source.warnings[0]
    # 指定した場合は、既定でなくても警告しない
    assert open_loopback_source("5").warnings == ()


@pytest.mark.parametrize(
    ("result", "message"),
    [
        ({"name": "Headphones [Loopback]"}, "に変わっています"),
        (OSError("invalid device"), "見つかりません"),
    ],
)
def test_wasapi_source_open_rejects_changed_device(
    monkeypatch: pytest.MonkeyPatch, result: object, message: str
) -> None:
    module, pa, _stream = _fake_pyaudio()
    pa.get_device_info_by_index.side_effect = [result]
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    source = WasapiLoopbackSource(_device(index=5, name="Speakers"))

    with pytest.raises(FatalStartupError, match=message) as excinfo:
        source.open()
    # 開始時の表示と同じ番号でも、対象のデバイスが分かるようにする
    assert "[5] Speakers のループバックの番号 105" in str(excinfo.value)
    pa.open.assert_not_called()
    pa.terminate.assert_called_once()


@pytest.mark.parametrize(
    ("selector", "default_name", "fails"),
    [
        (None, "Speakers", False),
        (None, "Headset", True),
        (None, OSError("no default"), True),
        # 指定した場合は、既定が変わっても開く
        ("5", "Headset", False),
    ],
)
def test_wasapi_source_open_checks_default_device(
    monkeypatch: pytest.MonkeyPatch, selector: str | None, default_name: object, fails: bool
) -> None:
    module, pa, _stream = _fake_pyaudio()
    # 既定の番号がずれていても、名前で比べる
    pa.get_host_api_info_by_type.return_value = {"defaultOutputDevice": 9}

    def _info(index: int) -> dict[str, object]:
        if index != 9:
            return {"name": "Speakers [Loopback]"}
        if isinstance(default_name, OSError):
            raise default_name
        return {"name": default_name}

    pa.get_device_info_by_index.side_effect = _info
    monkeypatch.setattr("loopscribe.audio.wasapi._import_pyaudio", lambda: module)
    devices = [_device(index=5, name="Speakers", is_default=True)]
    monkeypatch.setattr("loopscribe.audio.wasapi.list_output_devices", lambda: devices)
    source = open_loopback_source(selector)

    if fails:
        with pytest.raises(FatalStartupError, match="既定の出力デバイス"):
            source.open()
        pa.open.assert_not_called()
        pa.terminate.assert_called_once()
    else:
        source.open()
        pa.open.assert_called_once()
    source.close()
