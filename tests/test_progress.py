"""progress の単体テスト。"""

from __future__ import annotations

from io import StringIO
from typing import Any

import pytest
from rich.console import Console
from rich.progress import Progress

from loopscribe.progress import (
    ProgressReporter,
    RecordingReporter,
    floored_percentage,
    format_duration,
    format_size,
    lag_seconds,
    model_loading_status,
    progress_ratio,
)


def test_format_duration() -> None:
    assert format_duration(0) == "00:00:00"
    assert format_duration(12.9) == "00:00:12"
    assert format_duration(3661) == "01:01:01"
    assert format_duration(-1.0) == "00:00:00"


def test_lag_and_ratio() -> None:
    assert lag_seconds(10.0, 15.0) == 5.0
    assert lag_seconds(15.0, 10.0) == 0.0
    assert progress_ratio(0.0, 0.0) == 0.0
    assert progress_ratio(5.0, 10.0) == 0.5
    assert progress_ratio(12.0, 10.0) == 1.0


def test_progress_reporter_updates_without_tty() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    with ProgressReporter(console, enabled=False) as reporter:
        assert reporter.enabled is False
        reporter.update(12.0, 30.0)
        reporter.update(30.0, 30.0)


def test_progress_reporter_enabled_flag() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, width=120, highlight=False)
    with ProgressReporter(console, enabled=True) as reporter:
        assert reporter.enabled is True
        reporter.update(90.0, 120.0)


def test_progress_reporter_fixed_total_shows_audio_length() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, width=120, highlight=False)
    with ProgressReporter(console, enabled=True, total_seconds=600.0) as reporter:
        reporter.update(300.0, 30.0)
    out = stream.getvalue()
    assert "処理済み 00:05:00 / 音声 00:10:00" in out
    assert "50%" in out
    assert "遅れ" not in out


@pytest.mark.parametrize(
    ("completed", "total", "expected"),
    [
        (0.0, 1e-6, 0),
        (50.0, 100.0, 50),
        # 約2時間の録音で、遅れが30秒
        (7170.0, 7200.0, 99),
        (7199.999, 7200.0, 99),
        (7200.0, 7200.0, 100),
    ],
)
def test_floored_percentage(completed: float, total: float, expected: int) -> None:
    assert floored_percentage(completed, total) == expected


@pytest.mark.parametrize("total_seconds", [None, 7200.0])
def test_progress_reporter_does_not_round_up_to_100_percent(total_seconds: float | None) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, width=120, highlight=False)
    with ProgressReporter(console, enabled=True, total_seconds=total_seconds) as reporter:
        reporter.update(7170.0, 7200.0)
    out = stream.getvalue()
    assert "99%" in out
    assert "100%" not in out


def test_format_size() -> None:
    assert format_size(0) == "0.0MB"
    assert format_size(44) == "0.0MB"
    assert format_size(115 * 1024 * 1024) == "115.0MB"
    assert format_size(-1) == "0.0MB"


def test_recording_reporter_disabled_without_tty() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    with RecordingReporter(console) as reporter:
        assert reporter.enabled is False
        reporter.update(3.0, 96_044)
    assert stream.getvalue() == ""


def test_recording_reporter_shows_time_and_size() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, width=120, highlight=False)
    with RecordingReporter(console) as reporter:
        assert reporter.enabled is True
        reporter.update(3661.0, 2 * 1024 * 1024)
    text = stream.getvalue()
    assert "録音 01:01:01" in text
    assert "2.0MB" in text


def test_model_loading_status_non_tty() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    with model_loading_status(console, model_name="tiny"):
        pass
    text = stream.getvalue()
    assert "モデルを読み込み中: tiny" in text
    assert "モデルの読み込みが完了しました" in text


@pytest.mark.parametrize("error", [OSError("broken console"), SystemExit(1)])
def test_reporters_ignore_display_failures(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    def _fail(*_args: object, **_kwargs: object) -> None:
        raise error

    for name in ("start", "stop", "update"):
        monkeypatch.setattr(Progress, name, _fail)
    console = Console(file=StringIO(), force_terminal=True)

    with ProgressReporter(console) as reporter:
        reporter.update(1.0, 2.0)
    with RecordingReporter(console) as recording:
        recording.update(1.0, 100)


@pytest.mark.parametrize("reporter_class", [ProgressReporter, RecordingReporter])
def test_reporter_keeps_updating_after_first_render_fails(
    monkeypatch: pytest.MonkeyPatch,
    reporter_class: type[ProgressReporter] | type[RecordingReporter],
) -> None:
    def _fail(_self: Progress) -> None:
        raise OSError("broken console")

    console = Console(file=StringIO(), force_terminal=True)
    reporter = reporter_class(console)
    original = Progress.add_task

    def _add_task_then_fail(self: Progress, *args: Any, **kwargs: Any) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(Progress, "refresh", _fail)
            original(self, *args, **kwargs)

    monkeypatch.setattr(Progress, "add_task", _add_task_then_fail)

    with reporter:
        assert reporter._task_id is not None


@pytest.mark.parametrize(("total_seconds", "width"), [(None, 56), (None, 50), (7200.0, 40)])
def test_progress_percentage_is_not_truncated_on_narrow_console(
    total_seconds: float | None, width: int
) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, width=width, highlight=False)
    with ProgressReporter(console, enabled=True, total_seconds=total_seconds) as reporter:
        reporter.update(7170.0, 7200.0)
    assert "99%" in stream.getvalue()
