"""文字起こし結果の出力(コンソールと txt)。"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, TextIO

from rich.console import Console
from rich.text import Text

from loopscribe.constants import OUTPUT_ENCODING, OUTPUT_NAME_STRIP_SUFFIXES
from loopscribe.errors import InvalidOutputNameError

_PATH_SEPARATORS = ("/", "\\")
# Windows のファイル名に使えない文字(区切り文字と制御文字は、別に調べる)
_FORBIDDEN_CHARS = '<>:"|?*'
# Windows の予約デバイス名。拡張子を付けても、デバイスとして扱われることがある
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{device}{number}" for device in ("COM", "LPT") for number in "123456789¹²³"}
)

# 出力の失敗として扱う例外。rich の Console は、出力先のパイプが閉じると SystemExit を出す
OUTPUT_ERRORS = (Exception, SystemExit)


def error_text(message: object) -> Text:
    """「エラー:」を付けたコンソール表示。`message` の角括弧などは書式として解釈しない。"""
    return Text.assemble(("エラー:", "red"), " ", str(message))


def warning_text(message: object) -> Text:
    """「警告:」を付けたコンソール表示。`message` の角括弧などは書式として解釈しない。"""
    return Text.assemble(("警告:", "yellow"), " ", str(message))


def print_safely(console: Console, text: Text, *, plain: str) -> bool:
    """`text` をコンソールに出す。出せなければ `plain` を標準エラー出力に出して False を返す。"""
    try:
        console.print(text, soft_wrap=True)
    except OUTPUT_ERRORS:
        pass
    else:
        # パイプが閉じた後の rich の Console は quiet になり、例外を出さずに捨てる
        if not console.quiet:
            return True
    # 表示中の rich は sys.stderr を同じ Console に差し替えるので、元の標準エラー出力に書く。
    # 標準エラー出力が無い(None)ときに print すると、標準出力に書いてしまうので何もしない
    stderr = sys.__stderr__
    if stderr is not None:
        with contextlib.suppress(OSError, ValueError):
            print(plain, file=stderr, flush=True)
    return False


def normalize_output_name(
    name: str,
    *,
    strip_suffixes: tuple[str, ...] = OUTPUT_NAME_STRIP_SUFFIXES,
) -> str:
    """`-n/--output-name` の値を、拡張子なしの名前にする。

    末尾の拡張子(`strip_suffixes`。大文字小文字は区別しない)は1つだけ取り除く。
    次の名前は `InvalidOutputNameError`。出力先の OS によらず、Windows の規則で調べる。

    - パスの区切り文字、`< > : " | ? *`、制御文字を含む名前
    - 空の名前(拡張子を取り除いた後。以下も同じ)
    - 末尾が空白かピリオドの名前
    - 予約デバイス名(`CON`、`NUL` など。`CON.log` のように、後ろに拡張子が付く形を含む)
    """
    # 制御文字はそのまま表示すると端末の表示が乱れるので、エスケープして出す
    if any(char < " " for char in name):
        raise InvalidOutputNameError(f"出力名に制御文字は使えません: {name!r}")
    if any(sep in name for sep in _PATH_SEPARATORS):
        raise InvalidOutputNameError(
            f"出力名にパスの区切り文字は使えません(保存先は -o で指定してください): {name}"
        )
    forbidden = [char for char in _FORBIDDEN_CHARS if char in name]
    if forbidden:
        raise InvalidOutputNameError(f"出力名に {' '.join(forbidden)} は使えません: {name}")
    stem = name
    lower = name.lower()
    for suffix in strip_suffixes:
        if lower.endswith(suffix.lower()):
            stem = name[: -len(suffix)]
            break
    if not stem.strip():
        raise InvalidOutputNameError(f"出力名が空です: {name!r}")
    if stem.endswith((" ", ".")):
        raise InvalidOutputNameError(f"出力名の末尾に空白とピリオドは使えません: {name!r}")
    if stem.partition(".")[0].rstrip(" ").upper() in _RESERVED_NAMES:
        raise InvalidOutputNameError(f"出力名に Windows の予約デバイス名は使えません: {name}")
    return stem


def unique_output_path(output_dir: Path, stem: str, suffix: str) -> Path:
    """`output_dir/stem+suffix` を返す。同名のファイルがあれば `_2`、`_3` … を付ける。

    リンク切れのシンボリックリンクも、同名のファイルとみなす(新規作成できないため)。
    """
    path = output_dir / f"{stem}{suffix}"
    number = 2
    while path.exists(follow_symlinks=False):
        path = output_dir / f"{stem}_{number}{suffix}"
        number += 1
    return path


def check_output_writable(path: Path) -> bool:
    """`path` を新規作成できるかを、実際に作って確かめる。できなければ OSError。

    権限や名前の長さは OS ごとに扱いが違うので、調べずに試す。
    作ったファイルとディレクトリは消す。同名のファイルがあれば、何もしない。
    作ったファイルを消せずに残った場合だけ False を返す。
    """
    # 深い順に並ぶので、この順で消せる
    missing = [parent for parent in (path.parent, *path.parent.parents) if not parent.exists()]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.open("xb").close()
        except FileExistsError:
            return True
        try:
            path.unlink()
        except OSError:
            return False
        return True
    finally:
        for directory in missing:
            with contextlib.suppress(OSError):
                directory.rmdir()


@dataclass(frozen=True)
class AbsoluteSegment:
    """録音開始からの絶対時刻を持つセグメント。"""

    start: float
    end: float
    text: str


class Sink(Protocol):
    """セグメントを受け取る出力先。"""

    def write(self, segment: AbsoluteSegment) -> None: ...

    def close(self) -> None: ...


def format_timestamp(seconds: float) -> str:
    """経過秒を [HH:MM:SS] にする。時間は 100 以上でもよい。"""
    if seconds < 0:
        raise ValueError("seconds は 0 以上であること")
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_line(start_seconds: float, text: str) -> str:
    """本文1行。コンソールと txt で共通。"""
    return f"[{format_timestamp(start_seconds)}] {text}"


def format_header(
    started_at: datetime,
    *,
    model_name: str,
    input_name: str | None = None,
) -> str:
    """txt 先頭のヘッダ行。`input_name` はファイル入力(`transcribe`)のときの入力ファイル名。"""
    stamp = started_at.strftime("%Y-%m-%d %H:%M:%S")
    if input_name is not None:
        return f"# loopscribe 入力: {input_name} / 処理開始: {stamp} / モデル: {model_name}"
    return f"# loopscribe 開始: {stamp} / モデル: {model_name}"


class ConsoleSink:
    """rich.Console へ本文を出す Sink。"""

    def __init__(self, console: Console) -> None:
        self._console = console

    def write(self, segment: AbsoluteSegment) -> None:
        text = segment.text.strip()
        if not text:
            return
        # 本文は書式として解釈せず、そのまま出す。非TTYでも1セグメント1行にする(折り返さない)
        self._console.print(
            format_line(segment.start, text), markup=False, emoji=False, soft_wrap=True
        )

    def close(self) -> None:
        return


class TxtSink:
    """UTF-8 の txt へ1セグメントごとに flush する Sink。

    既存のファイルは上書きしない(あれば `FileExistsError`)。
    """

    def __init__(
        self,
        path: Path | str,
        *,
        started_at: datetime,
        model_name: str,
        input_name: str | None = None,
        encoding: str = OUTPUT_ENCODING,
    ) -> None:
        self._path = Path(path)
        self._file: TextIO = self._path.open("x", encoding=encoding, newline="\n")
        try:
            header = format_header(started_at, model_name=model_name, input_name=input_name)
            self._file.write(header + "\n")
            self._file.flush()
        except Exception:
            # 閉じるときの flush も失敗することがあるので、元の例外を優先する
            with contextlib.suppress(OSError):
                self._file.close()
            # この呼び出しで新規作成したファイルなので、消してよい
            with contextlib.suppress(OSError):
                self._path.unlink()
            raise

    @property
    def path(self) -> Path:
        return self._path

    def write(self, segment: AbsoluteSegment) -> None:
        text = segment.text.strip()
        if not text:
            return
        self._file.write(format_line(segment.start, text) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class MultiSink:
    """複数の Sink へ同じセグメントを渡す。

    どれかが失敗しても残りの Sink には渡し、最初の例外を最後に送出する。
    """

    def __init__(self, sinks: list[Sink]) -> None:
        self._sinks = list(sinks)

    def write(self, segment: AbsoluteSegment) -> None:
        self._call_all([lambda sink=sink: sink.write(segment) for sink in self._sinks])

    def close(self) -> None:
        self._call_all([sink.close for sink in self._sinks])

    def _call_all(self, calls: list[Callable[[], None]]) -> None:
        error: BaseException | None = None
        for call in calls:
            try:
                call()
            except OUTPUT_ERRORS as exc:
                error = error or exc
        if error is not None:
            raise error
