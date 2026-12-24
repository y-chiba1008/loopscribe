"""cli の単体テスト。"""

from __future__ import annotations

import _thread
import os
import re
import signal
import sys
import threading
import tomllib
import wave
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

from loopscribe.audio.wasapi import OutputDeviceInfo, resolve_device
from loopscribe.audio.wavfile import WavFileSource
from loopscribe.cli import (
    OutputTarget,
    _handle_sigint,
    app,
    run_file_transcription,
    run_transcription,
)
from loopscribe.config import read_raw
from loopscribe.errors import DeviceNotFoundError, FatalStartupError, ModelUnavailableError
from loopscribe.models.kotoba import KotobaModel
from loopscribe.models.small import SmallModel
from loopscribe.output import TxtSink
from loopscribe.transcriber import FakeTranscriber, Segment

runner = CliRunner()


def _fake_device() -> OutputDeviceInfo:
    return OutputDeviceInfo(
        index=5,
        name="Speakers",
        sample_rate=48_000,
        channels=2,
        is_default=True,
        loopback_index=15,
        loopback_name="Speakers [Loopback]",
        loopback_sample_rate=48_000,
        loopback_channels=2,
    )


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert f"loopscribe {version}" in result.stdout


def test_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "start" in result.stdout
    assert "record" in result.stdout
    assert "transcribe" in result.stdout
    assert "download-model" in result.stdout
    assert "devices" in result.stdout


def test_start_rejects_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    result = runner.invoke(app, ["start"])
    assert result.exit_code == 1
    assert "Windows" in result.stdout


def test_devices_rejects_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    result = runner.invoke(app, ["devices"])
    assert result.exit_code == 1
    assert "Windows" in result.stdout


def test_start_help_shows_options() -> None:
    result = runner.invoke(app, ["start", "--help"])
    assert result.exit_code == 0
    assert "--device" in result.stdout
    assert "--output-dir" in result.stdout
    assert "--model" in result.stdout


def test_download_model_help() -> None:
    result = runner.invoke(app, ["download-model", "--help"])
    assert result.exit_code == 0
    assert "--model" in result.stdout


def test_download_model_defaults_to_small(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []
    monkeypatch.setattr(
        SmallModel, "download", lambda self: called.append(self.name) or Path("/cache/small")
    )
    result = runner.invoke(app, ["download-model"])
    assert result.exit_code == 0
    assert called == ["small"]
    assert "取得完了" in result.stdout


def test_download_model_kotoba(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []
    monkeypatch.setattr(
        KotobaModel, "download", lambda self: called.append(self.name) or Path("/cache/kotoba")
    )
    result = runner.invoke(app, ["download-model", "--model", "kotoba"])
    assert result.exit_code == 0
    assert called == ["kotoba"]
    assert "kotoba-tech/kotoba-whisper-v2.0-faster" in result.stdout


def test_download_model_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(self: SmallModel) -> Path:
        raise ModelUnavailableError("モデル 'small' の取得に失敗しました: network down")

    monkeypatch.setattr(SmallModel, "download", _raise)
    result = runner.invoke(app, ["download-model"])
    assert result.exit_code == 1
    assert "エラー" in result.stdout


def test_download_model_rejects_unknown_model() -> None:
    result = runner.invoke(app, ["download-model", "--model", "large"])
    assert result.exit_code == 2


def test_devices_lists_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    devices = [_fake_device()]
    printed: list[tuple[object, object]] = []

    fake_wasapi = SimpleNamespace(
        list_output_devices=lambda: devices,
        print_device_list=lambda devs, console=None: printed.append((devs, console)),
    )
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)

    result = runner.invoke(app, ["devices"])
    assert result.exit_code == 0
    assert printed
    assert printed[0][0] == devices
    assert isinstance(printed[0][1], Console)


def test_devices_device_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    def _raise() -> list[OutputDeviceInfo]:
        raise DeviceNotFoundError("ループバック可能な出力デバイスが見つかりません。")

    fake_wasapi = SimpleNamespace(
        list_output_devices=_raise,
        print_device_list=lambda *_a, **_k: None,
    )
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)

    result = runner.invoke(app, ["devices"])
    assert result.exit_code == 1
    assert "エラー" in result.stdout


def test_start_opens_loopback_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    opened: list[str | None] = []

    class FakeSource:
        sample_rate = 48_000
        channels = 2
        device_label = "[5] Speakers"
        warnings = ()

        def open(self) -> None:
            pass

        def __iter__(self):
            return iter(())

        def close(self) -> None:
            return None

    fake_wasapi = SimpleNamespace(
        open_loopback_source=lambda device: opened.append(device) or FakeSource(),
    )
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)
    models: list[str] = []
    monkeypatch.setattr(
        "loopscribe.cli.run_transcription",
        lambda source, console, output_dir, model_name, output, device_label: (
            models.append(model_name) or 0
        ),
    )

    result = runner.invoke(app, ["start", "--device", "Speakers"])
    assert result.exit_code == 0
    assert opened == ["Speakers"]
    assert models == ["small"]

    result = runner.invoke(app, ["start", "--model", "kotoba"])
    assert result.exit_code == 0
    assert models == ["small", "kotoba"]


def test_start_rejects_unknown_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    result = runner.invoke(app, ["start", "--model", "large"])
    assert result.exit_code == 2


def test_start_help_shows_output_name() -> None:
    result = runner.invoke(app, ["start", "--help"])
    assert result.exit_code == 0
    assert "--output-name" in result.stdout


def test_start_rejects_path_in_output_name_before_opening_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    opened: list[str | None] = []
    fake_wasapi = SimpleNamespace(
        open_loopback_source=lambda device: opened.append(device) or _EmptySource(),
    )
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)

    result = runner.invoke(app, ["start", "-n", "notes/meeting"])
    assert result.exit_code == 1
    assert "エラー" in result.stdout
    assert opened == []


@pytest.mark.parametrize("command", ["start", "record"])
def test_rejects_windows_invalid_output_name_before_opening_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    opened = _patch_start(monkeypatch, _FakeSpec())
    result = runner.invoke(app, [command, "-o", str(tmp_path), "-n", "D:memo"])
    assert result.exit_code == 1
    assert "エラー" in result.stdout
    assert opened == []
    assert list(tmp_path.iterdir()) == []


class _EmptySource:
    sample_rate = 16_000
    channels = 1
    device_label = "[5] Speakers"
    warnings: tuple[str, ...] = ()

    def open(self) -> None:
        pass

    def __iter__(self):
        return iter(())

    def close(self) -> None:
        return None


class _FakeSpec:
    repo_id = "fake/model"

    def __init__(
        self,
        on_ensure: Callable[[], None] | None = None,
        transcriber: FakeTranscriber | None = None,
        on_load: Callable[[], None] | None = None,
    ) -> None:
        self._on_ensure = on_ensure
        self.available = True
        self._on_load = on_load
        self._transcriber = transcriber or FakeTranscriber()

    def is_available(self) -> bool:
        return self.available

    def ensure(self) -> Path:
        if self._on_ensure is not None:
            self._on_ensure()
        return Path("/cache/fake")

    def load(self, model_path: Path) -> FakeTranscriber:
        if self._on_load is not None:
            self._on_load()
        return self._transcriber


def _patch_start(monkeypatch: pytest.MonkeyPatch, spec: _FakeSpec) -> list[str | None]:
    monkeypatch.setattr(sys, "platform", "win32")
    opened: list[str | None] = []
    fake_wasapi = SimpleNamespace(
        open_loopback_source=lambda device: opened.append(device) or _EmptySource(),
    )
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)
    monkeypatch.setattr("loopscribe.cli.get_model", lambda name: spec)
    return opened


@pytest.mark.parametrize("name", ["meeting", "meeting.txt"])
def test_start_writes_output_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    _patch_start(monkeypatch, _FakeSpec())
    result = runner.invoke(app, ["start", "-o", str(tmp_path), "-n", name])
    assert result.exit_code == 0
    assert [p.name for p in tmp_path.iterdir()] == ["meeting.txt"]
    assert "警告" not in result.stdout


def test_start_default_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patch_start(monkeypatch, _FakeSpec())
    result = runner.invoke(app, ["start", "-o", str(tmp_path)])
    assert result.exit_code == 0
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert re.fullmatch(r"loopscribe_\d{8}_\d{6}\.txt", files[0].name)


def test_start_warns_existing_name_before_loading_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "meeting.txt").write_text("既存", encoding="utf-8")
    opened = _patch_start(monkeypatch, _FakeSpec())

    result = runner.invoke(app, ["start", "-o", str(tmp_path), "-n", "meeting"])
    assert result.exit_code == 0
    assert opened == [None]
    assert (tmp_path / "meeting.txt").read_text(encoding="utf-8") == "既存"
    assert (tmp_path / "meeting_2.txt").is_file()
    out = result.stdout
    assert out.count("警告") == 1
    assert out.index("meeting_2.txt に保存します") < out.index("モデルの読み込みが完了しました")


def test_start_numbers_file_created_while_loading_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _create_same_name() -> None:
        (tmp_path / "meeting.txt").write_text("読み込み中に作られた", encoding="utf-8")

    _patch_start(monkeypatch, _FakeSpec(on_ensure=_create_same_name))

    result = runner.invoke(app, ["start", "-o", str(tmp_path), "-n", "meeting"])
    assert result.exit_code == 0
    assert (tmp_path / "meeting.txt").read_text(encoding="utf-8") == "読み込み中に作られた"
    assert (tmp_path / "meeting_2.txt").is_file()
    assert "meeting_2.txt に保存します" in result.stdout


@pytest.mark.parametrize("command", ["start", "transcribe", "record"])
def test_renumbers_from_requested_name_when_numbered_file_appears(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    """起動時に選んだ `meeting_2` が作成前に作られたら、`meeting_2_2` でなく `meeting_3` にする。"""
    suffix = ".wav" if command == "record" else ".txt"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / f"meeting{suffix}").write_bytes(b"existing")

    def _create_numbered() -> None:
        (out_dir / f"meeting_2{suffix}").write_bytes(b"created later")

    args = [command, "-o", str(out_dir), "-n", "meeting"]
    if command == "record":

        class _Source(_EmptySource):
            def open(self) -> None:
                _create_numbered()

        _patch_record(monkeypatch, _Source)
    else:
        _patch_start(monkeypatch, _FakeSpec(on_ensure=_create_numbered))
    if command == "transcribe":
        input_path = tmp_path / "input.wav"
        _write_wav(input_path, seconds=1.0)
        args.insert(1, str(input_path))

    result = runner.invoke(app, args)

    assert result.exit_code == 0
    assert (out_dir / f"meeting_2{suffix}").read_bytes() == b"created later"
    assert sorted(p.name for p in out_dir.iterdir()) == [
        f"meeting{suffix}",
        f"meeting_2{suffix}",
        f"meeting_3{suffix}",
    ]
    assert f"meeting{suffix} は既にあるため、meeting_3{suffix} に保存します" in result.stdout


def test_warns_when_renumbering_returns_to_requested_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "meeting.txt").write_text("既存", encoding="utf-8")

    def _move_original_and_create_numbered() -> None:
        (tmp_path / "meeting.txt").rename(tmp_path / "moved.txt")
        (tmp_path / "meeting_2.txt").write_text("後から作られた", encoding="utf-8")

    _patch_start(monkeypatch, _FakeSpec(on_ensure=_move_original_and_create_numbered))

    result = runner.invoke(app, ["start", "-o", str(tmp_path), "-n", "meeting"])

    assert result.exit_code == 0
    assert (tmp_path / "meeting.txt").is_file()
    assert "保存先を meeting_2.txt から meeting.txt に変更します" in result.stdout


@pytest.mark.parametrize("output_name", ["meeting", None])
def test_create_error_shows_attempted_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, output_name: str | None
) -> None:
    """付け直した後の作成に失敗したら、実際に作ろうとしたパスを表示する。"""
    attempted: list[Path] = []

    def _fail_second(path: Path, **kwargs: object) -> None:
        attempted.append(path)
        if len(attempted) == 1:
            path.write_text("後から作られた", encoding="utf-8")
            raise FileExistsError(path)
        raise PermissionError("denied")

    _patch_start(monkeypatch, _FakeSpec())
    monkeypatch.setattr("loopscribe.cli.TxtSink", _fail_second)
    args = ["start", "-o", str(tmp_path)]
    if output_name is not None:
        args += ["-n", output_name]

    result = runner.invoke(app, args)

    assert result.exit_code == 1
    assert attempted[1].stem.endswith("_2")
    assert f"出力先に書き込めません: {attempted[1]}: denied" in result.stdout.replace("\n", "")


@pytest.mark.parametrize("command", ["start", "record"])
def test_numbers_dangling_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    suffix = ".wav" if command == "record" else ".txt"
    link = tmp_path / f"meeting{suffix}"
    link.symlink_to(tmp_path / "missing")
    if command == "record":
        _patch_record(monkeypatch)
    else:
        _patch_start(monkeypatch, _FakeSpec())

    result = runner.invoke(app, [command, "-o", str(tmp_path), "-n", "meeting"])

    assert result.exit_code == 0
    assert link.is_symlink()
    assert not (tmp_path / "missing").exists()
    assert (tmp_path / f"meeting_2{suffix}").is_file()


def _patch_record(monkeypatch: pytest.MonkeyPatch, source_factory=_EmptySource) -> list[str | None]:
    monkeypatch.setattr(sys, "platform", "win32")
    opened: list[str | None] = []
    fake_wasapi = SimpleNamespace(
        open_loopback_source=lambda device: opened.append(device) or source_factory(),
    )
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)
    monkeypatch.setattr(
        "loopscribe.cli.get_model",
        lambda name: pytest.fail("record はモデルを読み込まない"),
    )
    return opened


def test_record_rejects_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    result = runner.invoke(app, ["record"])
    assert result.exit_code == 1
    assert "Windows" in result.stdout


def test_record_help_shows_options() -> None:
    result = runner.invoke(app, ["record", "--help"])
    assert result.exit_code == 0
    assert "--device" in result.stdout
    assert "--output-dir" in result.stdout
    assert "--output-name" in result.stdout
    assert "--model" not in result.stdout


@pytest.mark.parametrize("name", ["meeting", "meeting.wav", "meeting.WAV"])
def test_record_writes_output_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    opened = _patch_record(monkeypatch)
    result = runner.invoke(app, ["record", "--device", "2", "-o", str(tmp_path), "-n", name])
    assert result.exit_code == 0
    assert opened == ["2"]
    assert [p.name for p in tmp_path.iterdir()] == ["meeting.wav"]
    with wave.open(str(tmp_path / "meeting.wav"), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 16_000)
    assert "警告" not in result.stdout


def test_record_default_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patch_record(monkeypatch)
    result = runner.invoke(app, ["record", "-o", str(tmp_path)])
    assert result.exit_code == 0
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert re.fullmatch(r"loopscribe_\d{8}_\d{6}\.wav", files[0].name)


def test_record_numbers_existing_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "meeting.wav").write_bytes(b"existing")
    _patch_record(monkeypatch)
    result = runner.invoke(app, ["record", "-o", str(tmp_path), "-n", "meeting"])
    assert result.exit_code == 0
    assert (tmp_path / "meeting.wav").read_bytes() == b"existing"
    assert (tmp_path / "meeting_2.wav").is_file()
    assert result.stdout.count("警告") == 1


def test_record_rejects_path_in_output_name_before_opening_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened = _patch_record(monkeypatch)
    result = runner.invoke(app, ["record", "-o", str(tmp_path), "-n", "notes\\meeting"])
    assert result.exit_code == 1
    assert "エラー" in result.stdout
    assert opened == []
    assert list(tmp_path.iterdir()) == []


def test_record_device_not_found_exits_1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _raise() -> _EmptySource:
        raise DeviceNotFoundError("出力デバイスが見つかりません: X")

    _patch_record(monkeypatch, source_factory=_raise)
    result = runner.invoke(app, ["record", "-o", str(tmp_path), "--device", "X"])
    assert result.exit_code == 1
    assert "loopscribe devices" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_record_capture_failure_exits_1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FailingSource(_EmptySource):
        def __iter__(self):
            raise OSError("device lost")

    _patch_record(monkeypatch, source_factory=FailingSource)
    result = runner.invoke(app, ["record", "-o", str(tmp_path), "-n", "meeting"])
    assert result.exit_code == 1
    assert "device lost" in result.stdout
    assert (tmp_path / "meeting.wav").is_file()


def _write_wav(path: Path, *, seconds: float, sample_rate: int = 16_000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(seconds * sample_rate) * channels)


def _patch_transcribe(monkeypatch: pytest.MonkeyPatch, spec: _FakeSpec | None = None) -> list[str]:
    """Windows 以外として、モデルを偽物にする。読み込んだモデル名を返す。"""
    monkeypatch.setattr(sys, "platform", "linux")
    loaded: list[str] = []
    fake_spec = spec or _FakeSpec()

    def _get_model(name: str) -> _FakeSpec:
        loaded.append(name)
        return fake_spec

    monkeypatch.setattr("loopscribe.cli.get_model", _get_model)
    return loaded


def test_transcribe_help_shows_options() -> None:
    result = runner.invoke(app, ["transcribe", "--help"])
    assert result.exit_code == 0
    assert "FILENAME" in result.stdout
    assert "--output-dir" in result.stdout
    assert "--output-name" in result.stdout
    assert "--model" in result.stdout
    assert "--device" not in result.stdout


def test_transcribe_writes_txt_named_after_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=2.0, sample_rate=48_000, channels=2)
    out_dir = tmp_path / "out"
    fake = FakeTranscriber([[Segment(start=0.5, end=1.0, text="こんにちは")]])
    spec = _FakeSpec(transcriber=fake)
    loaded = _patch_transcribe(monkeypatch, spec)

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(out_dir)])
    assert result.exit_code == 0
    assert loaded == ["small"]
    assert [p.name for p in out_dir.iterdir()] == ["meeting.txt"]
    lines = (out_dir / "meeting.txt").read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(
        r"# loopscribe 入力: meeting\.wav / 処理開始: [\d-]+ [\d:]+ / モデル: fake/model", lines[0]
    )
    assert lines[1:] == ["[00:00:00] こんにちは"]
    assert "[00:00:00] こんにちは" in result.stdout
    assert "警告" not in result.stdout


def test_transcribe_truncated_wav_warns_and_exits_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=5.0)
    # ヘッダ(44バイト)は5秒のまま、データを2秒ぶんにする
    with wav.open("r+b") as f:
        f.truncate(44 + 2 * 16_000 * 2)
    fake = FakeTranscriber([[Segment(start=0.5, end=1.0, text="こんにちは")]])
    _patch_transcribe(monkeypatch, _FakeSpec(transcriber=fake))

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    assert result.exit_code == 0
    assert result.stdout.count("警告") == 1
    assert "ヘッダ 00:00:05 / 実際の音声 00:00:02 / 不足 3.0秒" in result.stdout
    assert "こんにちは" in (tmp_path / "meeting.txt").read_text(encoding="utf-8")


def test_transcribe_output_name_and_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)
    (tmp_path / "notes.txt").write_text("既存", encoding="utf-8")
    loaded = _patch_transcribe(monkeypatch)

    result = runner.invoke(
        app, ["transcribe", str(wav), "-o", str(tmp_path), "-n", "notes.txt", "--model", "kotoba"]
    )
    assert result.exit_code == 0
    assert loaded == ["kotoba"]
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "既存"
    assert (tmp_path / "notes_2.txt").is_file()
    out = result.stdout
    assert out.count("警告") == 1
    assert out.index("notes_2.txt に保存します") < out.index("モデルの読み込みが完了しました")


def test_transcribe_missing_file_exits_1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loaded = _patch_transcribe(monkeypatch)
    result = runner.invoke(app, ["transcribe", str(tmp_path / "none.wav"), "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "入力ファイルがありません" in result.stdout
    assert loaded == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", [b"", b"not a wav file"])
def test_transcribe_invalid_wav_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes
) -> None:
    wav = tmp_path / "broken.wav"
    wav.write_bytes(content)
    loaded = _patch_transcribe(monkeypatch)
    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "wav を読み込めません" in result.stdout
    assert loaded == []
    assert [p.name for p in tmp_path.iterdir()] == ["broken.wav"]


def test_transcribe_rejects_non_pcm16_wav(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav = tmp_path / "u8.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(b"\x80" * 800)
    _patch_transcribe(monkeypatch)
    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "16bit" in result.stdout


def test_transcribe_rejects_path_in_output_name_before_loading_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)
    loaded = _patch_transcribe(monkeypatch)
    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path), "-n", "a/b"])
    assert result.exit_code == 1
    assert "エラー" in result.stdout
    assert loaded == []


def test_transcribe_rejects_reserved_output_name_before_loading_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)
    loaded = _patch_transcribe(monkeypatch)
    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path), "-n", "CON"])
    assert result.exit_code == 1
    assert "予約デバイス名" in result.stdout
    assert loaded == []


def test_transcribe_model_unavailable_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)

    def _raise() -> None:
        raise ModelUnavailableError("モデル 'small' の取得に失敗しました: network down")

    _patch_transcribe(monkeypatch, _FakeSpec(on_ensure=_raise))
    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "network down" in result.stdout
    assert not (tmp_path / "meeting.txt").exists()


def test_run_file_transcription_stopped_returns_130(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=5.0)
    _patch_transcribe(monkeypatch)
    stop = threading.Event()
    stop.set()
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)

    code = run_file_transcription(
        WavFileSource(wav),
        console=console,
        input_path=wav,
        output=OutputTarget(tmp_path / "meeting.txt", tmp_path / "meeting.txt"),
        stop_event=stop,
    )
    assert code == 130
    assert "中断しました" in stream.getvalue()
    assert (tmp_path / "meeting.txt").read_text(encoding="utf-8").startswith("# loopscribe 入力:")


def test_run_file_transcription_write_failure_returns_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """txt に書けなければ、終了コード1にして「終了しました」と出さない。"""
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=2.0)
    fake = FakeTranscriber([[Segment(start=0.5, end=1.0, text="こんにちは")]])
    _patch_transcribe(monkeypatch, _FakeSpec(transcriber=fake))

    def _fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("loopscribe.output.TxtSink.write", _fail)
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=200, highlight=False)

    code = run_file_transcription(
        WavFileSource(wav),
        console=console,
        input_path=wav,
        output=OutputTarget(tmp_path / "meeting.txt", tmp_path / "meeting.txt"),
    )
    assert code == 1
    output = stream.getvalue()
    assert "こんにちは" in output
    assert "disk full" in output
    assert "結果が欠けている可能性があります" in output
    assert "文字起こしを終了しました" not in output


def test_run_file_transcription_broken_console_keeps_txt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """途中からコンソールに書けなくても、txt に書き、stderr に知らせて終了コード1。"""

    class BreaksAtText(StringIO):
        broken = False

        def write(self, text: str) -> int:
            self.broken = self.broken or "こんにちは" in text
            if self.broken:
                raise OSError("disk full")
            return super().write(text)

    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=2.0)
    fake = FakeTranscriber([[Segment(start=0.5, end=1.0, text="こんにちは")]])
    _patch_transcribe(monkeypatch, _FakeSpec(transcriber=fake))
    console = Console(file=BreaksAtText(), force_terminal=False, width=200, highlight=False)
    stderr = StringIO()
    monkeypatch.setattr(sys, "__stderr__", stderr)

    code = run_file_transcription(
        WavFileSource(wav),
        console=console,
        input_path=wav,
        output=OutputTarget(tmp_path / "meeting.txt", tmp_path / "meeting.txt"),
    )
    assert code == 1
    assert "こんにちは" in (tmp_path / "meeting.txt").read_text(encoding="utf-8")
    error = stderr.getvalue()
    assert "出力の書き込みに失敗" in error
    assert "結果が欠けている可能性があります" in error


def test_run_file_transcription_read_failure_is_not_reported_as_finished(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FailingSource(WavFileSource):
        def open(self) -> None:
            pass

        def __iter__(self):
            yield from super().__iter__()
            raise OSError("read error")

    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=2.0)
    _patch_transcribe(monkeypatch)
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=200, highlight=False)

    code = run_file_transcription(
        FailingSource(wav),
        console=console,
        input_path=wav,
        output=OutputTarget(tmp_path / "meeting.txt", tmp_path / "meeting.txt"),
    )
    assert code == 1
    assert "結果が欠けている可能性があります" in stream.getvalue()
    assert "文字起こしを終了しました" not in stream.getvalue()


@pytest.mark.parametrize("error", [OSError("disk full"), SystemExit(1)])
def test_handle_sigint_sets_stop_even_if_print_fails(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    console = Console(file=StringIO())

    def _fail(*_args: object) -> None:
        raise error

    monkeypatch.setattr(console, "print", _fail)
    stop = threading.Event()
    interrupt = threading.Event()
    with _handle_sigint(console, stop, first_message="", interrupt=interrupt):
        signal.raise_signal(signal.SIGINT)
    assert stop.is_set()
    assert interrupt.is_set()


class _ForcedExit(BaseException):
    """`os._exit` の代わりに送出する例外。"""


def test_handle_sigint_stops_then_force_exits_and_restores_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1回目は停止の指示だけ、2回目は sink を閉じて130。抜けたら元のハンドラに戻す。"""
    events: list[str] = []

    def _exit(code: int) -> None:
        events.append(f"exit {code}")
        raise _ForcedExit

    monkeypatch.setattr("os._exit", _exit)
    previous = signal.getsignal(signal.SIGINT)
    stop = threading.Event()
    console = Console(file=StringIO())
    with (
        pytest.raises(_ForcedExit),
        _handle_sigint(
            console, stop, first_message="", on_force_exit=lambda: events.append("close")
        ),
    ):
        signal.raise_signal(signal.SIGINT)
        assert stop.is_set()
        assert events == []
        signal.raise_signal(signal.SIGINT)
    assert events == ["close", "exit 130"]
    assert signal.getsignal(signal.SIGINT) == previous


@pytest.mark.parametrize("command", ["start", "transcribe"])
def test_second_sigint_closes_txt_before_exit(
    command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`start` / `transcribe` の2回目の Ctrl+C は、txt を閉じてから130で終了する。"""
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=2.0)
    stop = threading.Event()
    exited = threading.Event()
    closed: list[Path] = []
    closed_at_exit: list[tuple[int, list[Path]]] = []

    class InterruptingTranscriber(FakeTranscriber):
        def transcribe(self, samples: np.ndarray) -> list[Segment]:
            _thread.interrupt_main(signal.SIGINT)
            # 1回目の処理を待たずに2回目を送ると、1回にまとめられる
            assert stop.wait(timeout=5.0)
            _thread.interrupt_main(signal.SIGINT)
            exited.wait(timeout=5.0)
            return []

    original_close = TxtSink.close

    def _close(sink: TxtSink) -> None:
        closed.append(sink.path)
        original_close(sink)

    def _exit(code: int) -> None:
        closed_at_exit.append((code, list(closed)))
        exited.set()
        raise _ForcedExit

    monkeypatch.setattr(TxtSink, "close", _close)
    monkeypatch.setattr("os._exit", _exit)
    spec = _FakeSpec(transcriber=InterruptingTranscriber())
    _patch_transcribe(monkeypatch, spec)
    console = Console(file=StringIO(), force_terminal=False, width=200)
    out = tmp_path / "meeting.txt"
    previous = signal.getsignal(signal.SIGINT)

    with pytest.raises(_ForcedExit):
        if command == "start":
            run_transcription(
                WavFileSource(wav),
                console=console,
                output_dir=tmp_path,
                output=OutputTarget(out, out),
                stop_event=stop,
            )
        else:
            run_file_transcription(
                WavFileSource(wav),
                console=console,
                input_path=wav,
                output=OutputTarget(out, out),
                stop_event=stop,
            )
    assert closed_at_exit == [(130, [out])]
    assert signal.getsignal(signal.SIGINT) == previous


def test_config_shows_defaults_when_file_missing(config_file: Path) -> None:
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert str(config_file) in result.stdout
    assert "未作成" in result.stdout
    assert "default-model = small" in result.stdout
    assert "既定" in result.stdout
    assert not config_file.exists()


def test_config_sets_and_clears_default_model(config_file: Path) -> None:
    result = runner.invoke(app, ["config", "default-model=kotoba"])
    assert result.exit_code == 0
    assert read_raw(config_file) == {"default-model": "kotoba"}
    assert "更新しました" in result.stdout

    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "default-model = kotoba" in result.stdout
    assert "設定ファイル" in result.stdout

    result = runner.invoke(app, ["config", "default-model="])
    assert result.exit_code == 0
    assert read_raw(config_file) == {}
    assert "既定に戻しました" in result.stdout


@pytest.mark.parametrize("argument", ["default-model=large", "nope=x", "default-model"])
def test_config_rejects_invalid_arguments(config_file: Path, argument: str) -> None:
    result = runner.invoke(app, ["config", argument])
    assert result.exit_code == 1
    assert "エラー" in result.stdout
    assert not config_file.exists()


def test_config_does_not_overwrite_broken_file(config_file: Path) -> None:
    config_file.write_text("broken = [\n", encoding="utf-8")
    result = runner.invoke(app, ["config", "default-model=kotoba"])
    assert result.exit_code == 1
    assert config_file.read_text(encoding="utf-8") == "broken = [\n"


def test_config_warns_on_broken_file_and_shows_defaults(config_file: Path) -> None:
    config_file.write_text('default-model = "kotoba\n', encoding="utf-8")
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "警告" in result.stdout
    assert "default-model = small" in result.stdout


def test_start_uses_config_default_model(
    monkeypatch: pytest.MonkeyPatch, config_file: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    fake_wasapi = SimpleNamespace(open_loopback_source=lambda device: _EmptySource())
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)
    models: list[str] = []
    monkeypatch.setattr(
        "loopscribe.cli.run_transcription",
        lambda source, console, output_dir, model_name, output, device_label: (
            models.append(model_name) or 0
        ),
    )
    runner.invoke(app, ["config", "default-model=kotoba"])

    result = runner.invoke(app, ["start"])
    assert result.exit_code == 0
    assert models == ["kotoba"]

    # CLI オプションは設定ファイルより優先する
    result = runner.invoke(app, ["start", "--model", "small"])
    assert result.exit_code == 0
    assert models == ["kotoba", "small"]


def test_start_warns_and_uses_small_when_config_is_invalid(
    monkeypatch: pytest.MonkeyPatch, config_file: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    fake_wasapi = SimpleNamespace(open_loopback_source=lambda device: _EmptySource())
    monkeypatch.setattr("loopscribe.cli._load_wasapi", lambda: fake_wasapi)
    models: list[str] = []
    monkeypatch.setattr(
        "loopscribe.cli.run_transcription",
        lambda source, console, output_dir, model_name, output, device_label: (
            models.append(model_name) or 0
        ),
    )
    config_file.write_text('default-model = "large"\n', encoding="utf-8")

    result = runner.invoke(app, ["start"])
    assert result.exit_code == 0
    assert models == ["small"]
    assert "警告" in result.stdout


def test_transcribe_uses_config_default_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_file: Path
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)
    loaded = _patch_transcribe(monkeypatch)
    config_file.write_text('default-model = "kotoba"\n', encoding="utf-8")

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])
    assert result.exit_code == 0
    assert loaded == ["kotoba"]


def test_download_model_uses_config_default_model(
    monkeypatch: pytest.MonkeyPatch, config_file: Path
) -> None:
    called: list[str] = []
    monkeypatch.setattr(
        KotobaModel, "download", lambda self: called.append(self.name) or Path("/cache/kotoba")
    )
    config_file.write_text('default-model = "kotoba"\n', encoding="utf-8")

    result = runner.invoke(app, ["download-model"])
    assert result.exit_code == 0
    assert called == ["kotoba"]


def test_config_does_not_crash_when_file_cannot_be_stated(
    monkeypatch: pytest.MonkeyPatch, config_file: Path
) -> None:
    original = Path.stat

    def fail_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == config_file:
            raise PermissionError("denied")
        return original(self, follow_symlinks=follow_symlinks)

    def fail_read(*args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "stat", fail_stat)
    monkeypatch.setattr(Path, "read_text", fail_read)
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "警告" in result.stdout
    assert "未作成" not in result.stdout


@pytest.mark.parametrize(
    ("argument", "shown"),
    [("default-model=[/]", "[/]"), ("[/x]=small", "[/x]"), ("[draft]", "[draft]")],
)
def test_config_shows_brackets_in_arguments(config_file: Path, argument: str, shown: str) -> None:
    """角括弧を含む値がエラー文に入っても、書式として解釈せずに表示する。"""
    result = runner.invoke(app, ["config", argument])
    assert result.exit_code == 1
    assert shown in result.stdout


def test_config_warning_shows_brackets(config_file: Path) -> None:
    config_file.write_text('default-model = "[/]"\n', encoding="utf-8")
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "[/]" in result.stdout


def test_transcribe_missing_file_shows_brackets(tmp_path: Path) -> None:
    result = runner.invoke(app, ["transcribe", "[draft] [/x].wav"])
    assert result.exit_code == 1
    assert "[draft] [/x].wav" in result.stdout


def test_transcribe_missing_long_path_is_not_wrapped(tmp_path: Path) -> None:
    """非TTYでは、80桁を超えるパスを含む表示も1行のまま出す。"""
    wav = tmp_path / ("long name " * 12 + ".wav")
    result = runner.invoke(app, ["transcribe", str(wav)])
    assert result.exit_code == 1
    assert result.stdout == f"エラー: 入力ファイルがありません: {wav}\n"


def test_handle_sigint_sets_stop_before_print(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Console(file=StringIO())
    stop = threading.Event()
    stopped_at_print: list[bool] = []
    monkeypatch.setattr(console, "print", lambda *_args: stopped_at_print.append(stop.is_set()))

    with _handle_sigint(console, stop, first_message=""):
        signal.raise_signal(signal.SIGINT)

    assert stopped_at_print == [True]


def test_handle_sigint_shows_cursor_before_force_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True)
    exits: list[tuple[int, str]] = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append((code, stream.getvalue())))
    console.show_cursor(False)

    with _handle_sigint(console, threading.Event(), first_message=""):
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)

    ((code, output),) = exits
    assert code == 130
    assert output.rfind("\x1b[?25h") > output.rfind("\x1b[?25l")


# --- 起動時の失敗(Issue #51) ---


def _assert_startup_error(result, *messages: str) -> None:
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "エラー" in result.stdout
    # rich の折り返しに左右されないように、改行を除いて調べる
    flat = result.stdout.replace("\n", "")
    for message in messages:
        assert message in flat


class _BrokenModelSpec(_FakeSpec):
    def load(self, model_path: Path) -> FakeTranscriber:
        raise RuntimeError("File model.bin is incomplete")


@pytest.mark.parametrize("command", ["start", "transcribe"])
def test_model_load_failure_shows_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    wav = tmp_path / "in.wav"
    _write_wav(wav, seconds=1.0)
    closed: list[bool] = []
    original_close = WavFileSource.close
    monkeypatch.setattr(
        WavFileSource, "close", lambda self: (closed.append(True), original_close(self))
    )
    if command == "start":
        _patch_start(monkeypatch, _BrokenModelSpec())
        args = ["start"]
    else:
        _patch_transcribe(monkeypatch, _BrokenModelSpec())
        args = ["transcribe", str(wav)]

    out_dir = tmp_path / "out"
    result = runner.invoke(app, [*args, "-o", str(out_dir)])

    _assert_startup_error(result, "読み込めません", "model.bin is incomplete", "削除してから")
    assert not out_dir.exists()
    if command == "transcribe":
        assert closed


@pytest.mark.parametrize("command", ["start", "transcribe", "record"])
@pytest.mark.parametrize("case", ["long_name", "parent_is_file"])
def test_unwritable_output_fails_before_loading_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, case: str
) -> None:
    wav = tmp_path / "in.wav"
    _write_wav(wav, seconds=1.0)
    if command == "record":
        opened = _patch_record(monkeypatch)
        args = ["record"]
    elif command == "start":
        opened = _patch_start(monkeypatch, _FakeSpec(on_ensure=lambda: pytest.fail("読み込んだ")))
        args = ["start"]
    else:
        opened = []
        _patch_transcribe(monkeypatch, _FakeSpec(on_ensure=lambda: pytest.fail("読み込んだ")))
        args = ["transcribe", str(wav)]
    if case == "long_name":
        args += ["-o", str(tmp_path), "-n", "a" * 300]
    else:
        (tmp_path / "file").write_text("", encoding="utf-8")
        args += ["-o", str(tmp_path / "file" / "sub")]

    result = runner.invoke(app, args)

    _assert_startup_error(result, "出力先に書き込めません")
    assert opened == []


@pytest.mark.parametrize("command", ["start", "transcribe"])
def test_txt_creation_failure_after_loading_model_shows_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    wav = tmp_path / "in.wav"
    _write_wav(wav, seconds=1.0)

    def _fail(*args: object, **kwargs: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("loopscribe.cli.TxtSink", _fail)
    if command == "start":
        _patch_start(monkeypatch, _FakeSpec())
        args = ["start"]
    else:
        _patch_transcribe(monkeypatch)
        args = ["transcribe", str(wav)]

    result = runner.invoke(app, [*args, "-o", str(tmp_path)])

    _assert_startup_error(result, "出力先に書き込めません", "denied")


def test_transcribe_broken_chunk_wav_shows_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_transcribe(monkeypatch)
    wav = tmp_path / "broken.wav"
    # RIFF の長さを超えるチャンクがあると、wave は RuntimeError を出す
    wav.write_bytes(b"RIFF\x14\0\0\0WAVELIST\x88\x13\0\0" + b"x" * 8)

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    _assert_startup_error(result, "wav を読み込めません", "壊れています")


def test_device_not_found_shows_hint_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    def _open(device: str | None) -> None:
        resolve_device(device, [_fake_device()])

    monkeypatch.setattr(
        "loopscribe.cli._load_wasapi", lambda: SimpleNamespace(open_loopback_source=_open)
    )

    result = runner.invoke(app, ["record", "--device", "999", "-o", str(tmp_path)])

    _assert_startup_error(result, "999")
    assert result.stdout.count("loopscribe devices") == 1


def test_output_dir_without_write_permission_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "in.wav"
    _write_wav(wav, seconds=1.0)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_dir.chmod(0o555)
    if os.access(out_dir, os.W_OK):
        pytest.skip("書き込みを禁止できない環境")
    _patch_transcribe(monkeypatch)

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(out_dir)])

    _assert_startup_error(result, "出力先に書き込めません")


def test_transcribe_unreadable_input_shows_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_transcribe(monkeypatch)

    result = runner.invoke(app, ["transcribe", str(tmp_path / ("a" * 300)), "-o", str(tmp_path)])

    _assert_startup_error(result, "wav を読み込めません")


def test_model_load_memory_error_does_not_suggest_deleting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _NoMemorySpec(_FakeSpec):
        def load(self, model_path: Path) -> FakeTranscriber:
            raise MemoryError

    wav = tmp_path / "in.wav"
    _write_wav(wav, seconds=1.0)
    _patch_transcribe(monkeypatch, _NoMemorySpec())

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    _assert_startup_error(result, "メモリが足りない")
    assert "削除" not in result.stdout


class _UnopenableSource(_EmptySource):
    def __init__(self) -> None:
        self.closed = False

    def open(self) -> None:
        raise FatalStartupError("ループバックストリームを開けませんでした")

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("command", ["start", "record"])
def test_open_failure_exits_1_without_output_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    source = _UnopenableSource()
    _patch_start(monkeypatch, _FakeSpec())
    monkeypatch.setattr(
        "loopscribe.cli._load_wasapi",
        lambda: SimpleNamespace(open_loopback_source=lambda device: source),
    )
    output_dir = tmp_path / "out"

    result = runner.invoke(app, [command, "-o", str(output_dir), "-n", "meeting"])

    _assert_startup_error(result, "開けませんでした", "loopscribe devices")
    assert "開始します" not in result.stdout
    assert "終了しました" not in result.stdout
    assert not list(output_dir.glob("*"))
    assert source.closed


@pytest.mark.parametrize(("command", "suffix"), [("start", ".txt"), ("record", ".wav")])
def test_source_is_opened_after_loading_model_and_before_creating_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, suffix: str
) -> None:
    events: list[str] = []
    output = tmp_path / f"meeting{suffix}"

    class OrderSource(_EmptySource):
        def open(self) -> None:
            events.append(f"open(exists={output.exists()})")

    spec = _FakeSpec(on_load=lambda: events.append("load"))
    _patch_start(monkeypatch, spec)
    monkeypatch.setattr(
        "loopscribe.cli._load_wasapi",
        lambda: SimpleNamespace(open_loopback_source=lambda device: OrderSource()),
    )

    result = runner.invoke(app, [command, "-o", str(tmp_path), "-n", "meeting"])

    assert result.exit_code == 0, result.stdout
    expected = ["load"] if command == "start" else []
    assert events == [*expected, "open(exists=False)"]
    assert output.exists()


@pytest.mark.parametrize("command", ["start", "record"])
def test_shows_device_name_and_selection_warnings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    class WarningSource(_EmptySource):
        device_label = "[5] Speakers [usb]"
        warnings = ("区別できません",)

    _patch_start(monkeypatch, _FakeSpec())
    monkeypatch.setattr(
        "loopscribe.cli._load_wasapi",
        lambda: SimpleNamespace(open_loopback_source=lambda device: WarningSource()),
    )

    result = runner.invoke(app, [command, "-o", str(tmp_path)])

    assert result.exit_code == 0, result.stdout
    assert "区別できません" in result.stdout
    started = result.stdout.index("録音を開始します")
    assert result.stdout.index("デバイス: [5] Speakers [usb]") > started


@pytest.mark.parametrize("available", [True, False])
def test_transcribe_announces_model_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, available: bool
) -> None:
    """未取得の場合だけ、取得の前にメッセージを1行出す。"""
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)
    console_output = StringIO()
    before_ensure: list[str] = []
    spec = _FakeSpec(on_ensure=lambda: before_ensure.append(console_output.getvalue()))
    spec.available = available
    _patch_transcribe(monkeypatch, spec)
    monkeypatch.setattr(
        "loopscribe.cli._make_console",
        lambda: Console(file=console_output, width=40, highlight=False),
    )

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    assert result.exit_code == 0
    expected = 0 if available else 1
    assert before_ensure[0].count("取得を始めます") == expected
    assert console_output.getvalue().count("取得を始めます") == expected


def test_transcribe_unreadable_cache_leaves_error_to_ensure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """未取得かどうかを調べられない場合は、`ensure` のエラーを出す。"""
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=1.0)

    def _raise_model_unavailable() -> None:
        raise ModelUnavailableError("キャッシュを読めません")

    def _raise_os_error() -> bool:
        raise PermissionError("denied")

    spec = _FakeSpec(on_ensure=_raise_model_unavailable)
    monkeypatch.setattr(spec, "is_available", _raise_os_error)
    _patch_transcribe(monkeypatch, spec)

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    assert result.exit_code == 1
    assert "キャッシュを読めません" in result.stdout
    assert "取得を始めます" not in result.stdout


@pytest.mark.parametrize(
    ("sample_rate", "missing_frames"),
    [
        # 欠けが0.5%未満(四捨五入では100%になる)
        (16_000, 160),
        # リサンプル後の長さが、丸めでヘッダの長さに届く欠け
        (48_000, 1),
    ],
)
def test_transcribe_slightly_truncated_wav_does_not_show_100_percent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sample_rate: int, missing_frames: int
) -> None:
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=5.0, sample_rate=sample_rate)
    with wav.open("r+b") as f:
        f.truncate(44 + (5 * sample_rate - missing_frames) * 2)
    _patch_transcribe(monkeypatch)
    console_output = StringIO()
    console = Console(file=console_output, force_terminal=True, width=120, highlight=False)
    monkeypatch.setattr("loopscribe.cli._make_console", lambda: console)

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    assert result.exit_code == 0
    output = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", console_output.getvalue())
    percentages = re.findall(r"(\d+)%", output)
    assert percentages
    # 途中の描画は別として、残る最後の表示が100%でないこと
    assert percentages[-1] == "99"


@pytest.mark.parametrize(("cause", "exit_code"), [("interrupt", 130), ("write_failure", 1)])
def test_transcribe_truncated_wav_stopped_midway_does_not_show_100_percent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cause: str, exit_code: int
) -> None:
    """最後のチャンクの推論中の Ctrl+C や出力の失敗でも、欠けがあれば100%にしない。"""
    wav = tmp_path / "meeting.wav"
    _write_wav(wav, seconds=5.0, sample_rate=48_000)
    with wav.open("r+b") as f:
        f.truncate(44 + (5 * 48_000 - 1) * 2)

    class _Transcriber(FakeTranscriber):
        def transcribe(self, samples: np.ndarray) -> list[Segment]:
            if cause == "interrupt":
                _thread.interrupt_main()
                # main スレッドがシグナルを処理するのを待つ
                threading.Event().wait(0.5)
            return [Segment(start=0.5, end=1.0, text="こんにちは")]

    def _fail_write(_self: TxtSink, _segment: object) -> None:
        raise OSError("disk full")

    if cause == "write_failure":
        monkeypatch.setattr(TxtSink, "write", _fail_write)
    _patch_transcribe(monkeypatch, _FakeSpec(transcriber=_Transcriber()))
    console_output = StringIO()
    console = Console(file=console_output, force_terminal=True, width=120, highlight=False)
    monkeypatch.setattr("loopscribe.cli._make_console", lambda: console)

    result = runner.invoke(app, ["transcribe", str(wav), "-o", str(tmp_path)])

    assert result.exit_code == exit_code
    output = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", console_output.getvalue())
    assert re.findall(r"(\d+)%", output)[-1] == "99"
