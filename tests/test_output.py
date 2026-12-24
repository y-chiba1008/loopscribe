"""output の単体テスト。"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

from loopscribe.errors import InvalidOutputNameError
from loopscribe.output import (
    AbsoluteSegment,
    ConsoleSink,
    MultiSink,
    TxtSink,
    check_output_writable,
    error_text,
    format_header,
    format_line,
    format_timestamp,
    normalize_output_name,
    print_safely,
    unique_output_path,
    warning_text,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("meeting", "meeting"),
        ("meeting.txt", "meeting"),
        ("meeting.wav", "meeting"),
        ("meeting.TXT", "meeting"),
        ("meeting.wav.txt", "meeting.wav"),
        ("meeting.mp3", "meeting.mp3"),
        ("会議 11月", "会議 11月"),
    ],
)
def test_normalize_output_name(name: str, expected: str) -> None:
    assert normalize_output_name(name) == expected


@pytest.mark.parametrize("name", ["notes/meeting", "notes\\meeting", "../meeting", "C:\\x"])
def test_normalize_output_name_rejects_path_separators(name: str) -> None:
    with pytest.raises(InvalidOutputNameError, match="-o"):
        normalize_output_name(name)


@pytest.mark.parametrize("name", ["", "  ", ".txt", ".wav"])
def test_normalize_output_name_rejects_empty(name: str) -> None:
    with pytest.raises(InvalidOutputNameError, match="空"):
        normalize_output_name(name)


@pytest.mark.parametrize("name", ["会議 10:00", "D:memo", "a?", "a<b", "a>b", 'a"b', "a|b", "a*"])
def test_normalize_output_name_rejects_forbidden_chars(name: str) -> None:
    with pytest.raises(InvalidOutputNameError, match="使えません"):
        normalize_output_name(name)


@pytest.mark.parametrize("name", ["a\x00b", "a\tb", "meeting\n", "a\x1fb", "x/\x1b[2J", "a:\x1b"])
def test_normalize_output_name_rejects_control_chars(name: str) -> None:
    with pytest.raises(InvalidOutputNameError, match="制御文字") as excinfo:
        normalize_output_name(name)
    assert str(excinfo.value).isprintable()


@pytest.mark.parametrize("name", ["meeting ", "meeting.", ".", "..", "meeting .txt", "a..wav"])
def test_normalize_output_name_rejects_trailing_space_or_period(name: str) -> None:
    with pytest.raises(InvalidOutputNameError, match="末尾"):
        normalize_output_name(name)


@pytest.mark.parametrize(
    "name",
    ["CON", "con", "PRN", "AUX", "NUL.txt", "CONIN$", "CONOUT$", "COM1", "lpt9", "COM¹"]
    + ["CON.log", "nul .2026"],
)
def test_normalize_output_name_rejects_reserved_names(name: str) -> None:
    with pytest.raises(InvalidOutputNameError, match="予約デバイス名"):
        normalize_output_name(name)


@pytest.mark.parametrize(
    "name", [".hidden", " meeting", "CONSOLE", "meeting.CON", "COM0", "COM10", "会議 10：00"]
)
def test_normalize_output_name_accepts_similar_names(name: str) -> None:
    assert normalize_output_name(name) == name


def test_unique_output_path_without_conflict(tmp_path: Path) -> None:
    assert unique_output_path(tmp_path, "meeting", ".txt") == tmp_path / "meeting.txt"


def test_unique_output_path_adds_number(tmp_path: Path) -> None:
    (tmp_path / "meeting.txt").write_text("")
    assert unique_output_path(tmp_path, "meeting", ".txt") == tmp_path / "meeting_2.txt"
    (tmp_path / "meeting_2.txt").write_text("")
    assert unique_output_path(tmp_path, "meeting", ".txt") == tmp_path / "meeting_3.txt"


def test_unique_output_path_skips_dangling_symlink(tmp_path: Path) -> None:
    (tmp_path / "meeting.txt").symlink_to(tmp_path / "missing")
    assert unique_output_path(tmp_path, "meeting", ".txt") == tmp_path / "meeting_2.txt"


def test_txt_sink_does_not_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "meeting.txt"
    path.write_text("既存", encoding="utf-8")
    with pytest.raises(FileExistsError):
        TxtSink(path, started_at=datetime(2026, 1, 1), model_name="small")
    assert path.read_text(encoding="utf-8") == "既存"


def test_unique_output_path_ignores_other_suffix(tmp_path: Path) -> None:
    (tmp_path / "meeting.wav").write_text("")
    assert unique_output_path(tmp_path, "meeting", ".txt") == tmp_path / "meeting.txt"


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(12.9) == "00:00:12"
    assert format_timestamp(3661) == "01:01:01"
    assert format_timestamp(3600 * 100) == "100:00:00"


def test_format_timestamp_rejects_negative() -> None:
    with pytest.raises(ValueError):
        format_timestamp(-0.1)


def test_format_line() -> None:
    assert format_line(41.2, "次の話題ですが…") == "[00:00:41] 次の話題ですが…"


def test_format_header() -> None:
    started = datetime(2026, 11, 2, 12, 34, 56)
    assert (
        format_header(started, model_name="small")
        == "# loopscribe 開始: 2026-11-02 12:34:56 / モデル: small"
    )


def test_format_header_with_input() -> None:
    started = datetime(2026, 11, 2, 12, 34, 56)
    assert (
        format_header(started, model_name="small", input_name="meeting.wav")
        == "# loopscribe 入力: meeting.wav / 処理開始: 2026-11-02 12:34:56 / モデル: small"
    )


def test_console_sink_prints_line() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    sink = ConsoleSink(console)
    sink.write(AbsoluteSegment(start=12.0, end=14.0, text="  こんにちは  "))
    sink.close()
    assert "[00:00:12] こんにちは" in stream.getvalue()


def test_console_sink_skips_blank() -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    sink = ConsoleSink(console)
    sink.write(AbsoluteSegment(start=0.0, end=1.0, text="   "))
    assert stream.getvalue() == ""


def test_txt_sink_writes_header_and_flushed_lines(tmp_path: Path) -> None:
    path = tmp_path / "out.txt"
    started = datetime(2026, 11, 2, 12, 34, 56)
    sink = TxtSink(path, started_at=started, model_name="small")
    sink.write(AbsoluteSegment(start=12.0, end=14.0, text="こんにちは"))
    sink.write(AbsoluteSegment(start=41.0, end=45.0, text="次の話題"))
    sink.close()

    text = path.read_text(encoding="utf-8")
    assert text == (
        "# loopscribe 開始: 2026-11-02 12:34:56 / モデル: small\n"
        "[00:00:12] こんにちは\n"
        "[00:00:41] 次の話題\n"
    )


def test_multi_sink_forwards(tmp_path: Path) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=120, highlight=False)
    path = tmp_path / "out.txt"
    multi = MultiSink(
        [
            ConsoleSink(console),
            TxtSink(path, started_at=datetime(2026, 1, 1, 0, 0, 0), model_name="tiny"),
        ]
    )
    multi.write(AbsoluteSegment(start=5.0, end=6.0, text="テスト"))
    multi.close()
    assert "[00:00:05] テスト" in stream.getvalue()
    assert "[00:00:05] テスト" in path.read_text(encoding="utf-8")


class _FailingSink:
    def __init__(self, error: BaseException) -> None:
        self._error = error

    def write(self, segment: AbsoluteSegment) -> None:
        raise self._error

    def close(self) -> None:
        raise self._error


@pytest.mark.parametrize("error", [OSError("broken"), SystemExit(1)])
def test_multi_sink_writes_remaining_sinks_on_error(tmp_path: Path, error: BaseException) -> None:
    """先の Sink が失敗しても、後の Sink には書いて閉じてから、例外を送出する。"""
    path = tmp_path / "out.txt"
    txt = TxtSink(path, started_at=datetime(2026, 1, 1), model_name="tiny")
    multi = MultiSink([_FailingSink(error), txt])

    with pytest.raises(type(error)):
        multi.write(AbsoluteSegment(start=5.0, end=6.0, text="テスト"))
    with pytest.raises(type(error)):
        multi.close()

    assert "[00:00:05] テスト" in path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        txt.write(AbsoluteSegment(start=7.0, end=8.0, text="閉じた後"))


@pytest.mark.parametrize("text", ["[music] 始", "[/music]", ":smile:", "[bold]x", "あ" * 200])
def test_console_sink_prints_text_as_is_on_one_line(text: str) -> None:
    """本文は書式や絵文字として解釈せず、非TTYでも折り返さない。"""
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=80, highlight=False)
    ConsoleSink(console).write(AbsoluteSegment(start=1.0, end=2.0, text=text))
    assert stream.getvalue() == f"[00:00:01] {text}\n"


@pytest.mark.parametrize(("make", "label"), [(error_text, "エラー"), (warning_text, "警告")])
def test_labeled_text_keeps_brackets(make: Callable[[object], Text], label: str) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=False, width=200, highlight=False)
    console.print(make(ValueError("[/] [draft] :smile:")))
    assert stream.getvalue() == f"{label}: [/] [draft] :smile:\n"


def test_print_safely_writes_to_original_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    """rich が sys.stderr を差し替えていても、元の標準エラー出力に書く。"""
    original = StringIO()
    monkeypatch.setattr(sys, "__stderr__", original)
    monkeypatch.setattr(sys, "stderr", StringIO())
    console = Console(file=StringIO(), quiet=True)

    assert not print_safely(console, Text("x"), plain="警告: x")
    assert original.getvalue() == "警告: x\n"


def test_check_output_writable_leaves_nothing(tmp_path: Path) -> None:
    check_output_writable(tmp_path / "a" / "b" / "out.txt")
    assert list(tmp_path.iterdir()) == []


def test_check_output_writable_keeps_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "out.txt"
    path.write_text("既存", encoding="utf-8")
    check_output_writable(path)
    assert path.read_text(encoding="utf-8") == "既存"


def test_check_output_writable_reports_leftover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _deny(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "unlink", _deny)
    assert check_output_writable(tmp_path / "out.txt") is False


def test_txt_sink_removes_file_when_header_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*args: object, **kwargs: object) -> str:
        raise OSError("disk full")

    monkeypatch.setattr("loopscribe.output.format_header", lambda *a, **k: _fail())
    path = tmp_path / "out.txt"
    with pytest.raises(OSError, match="disk full"):
        TxtSink(path, started_at=datetime(2026, 1, 1), model_name="small")
    assert not path.exists()
