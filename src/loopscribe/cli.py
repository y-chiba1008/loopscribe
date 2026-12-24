"""Typer による CLI。サブコマンド: start / record / transcribe / download-model / devices /
config。"""

from __future__ import annotations

import contextlib
import importlib.metadata
import math
import os
import signal
import stat
import sys
import threading
import wave
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.text import Text

from loopscribe.audio.source import AudioSource, LoopbackSource
from loopscribe.audio.wavfile import WavFileSource
from loopscribe.config import (
    DEFAULT_MODEL_KEY,
    ITEMS,
    Settings,
    config_path,
    load_settings,
    write_item,
)
from loopscribe.constants import (
    FILE_READ_AHEAD_SECONDS,
    OUTPUT_NAME_FORMAT,
    RECORDING_SUFFIX,
    TRANSCRIPT_SUFFIX,
)
from loopscribe.errors import (
    ConfigError,
    FatalStartupError,
    InvalidOutputNameError,
    ModelLoadError,
    ModelUnavailableError,
)
from loopscribe.model import cache_reset_hint
from loopscribe.models import DEFAULT_MODEL, MODELS, get_model
from loopscribe.models.base import ModelSpec
from loopscribe.output import (
    OUTPUT_ERRORS,
    ConsoleSink,
    MultiSink,
    TxtSink,
    check_output_writable,
    error_text,
    normalize_output_name,
    print_safely,
    unique_output_path,
    warning_text,
)
from loopscribe.pipeline import PipelineProgress, TranscriptionPipeline
from loopscribe.progress import (
    ProgressReporter,
    RecordingReporter,
    format_duration,
    model_loading_status,
)
from loopscribe.recorder import Recorder, WavWriter
from loopscribe.transcriber import Transcriber

app = typer.Typer(
    name="loopscribe",
    help="Windowsのシステム音声をローカルで日本語文字起こしする",
    no_args_is_help=True,
    add_completion=False,
)

# `--model` の選択肢。typer は Enum から選択肢とヘルプを作る
# 選択肢は MODELS から動的に作るので、静的な型チェッカーは Enum と認識できない
ModelName = StrEnum("ModelName", {name: name for name in MODELS})  # pyrefly: ignore[invalid-argument]

ModelOption = Annotated[
    ModelName | None,
    typer.Option(
        "--model",
        help=(
            "文字起こしのモデル。kotoba は small より高精度だが、遅くRAMも多く使う。"
            f"省略時は設定ファイルの {DEFAULT_MODEL_KEY}(未設定なら {DEFAULT_MODEL})"
        ),
    ),
]

DeviceOption = Annotated[
    str | None,
    typer.Option("--device", help="出力デバイス(番号、または名前の一部)。既定は既定デバイス"),
]

OutputDirOption = Annotated[
    Path,
    typer.Option(
        "-o",
        "--output-dir",
        help="出力ファイルの保存先ディレクトリ(既定: カレントディレクトリ)",
        # 書き込めるかは check_output_writable で調べる。ここで調べると終了コード2になる
        resolve_path=False,
    ),
]

OutputNameOption = Annotated[
    str | None,
    typer.Option(
        "-n",
        "--output-name",
        help=(
            "出力ファイルの名前(拡張子なし。末尾の .txt / .wav は取り除く)。"
            "同名のファイルがあれば _2, _3 … を付ける。既定: loopscribe_YYYYMMDD_HHMMSS"
        ),
    ),
]


def _version_callback(value: bool) -> None:
    if value:
        version = importlib.metadata.version("loopscribe")
        typer.echo(f"loopscribe {version}")
        raise typer.Exit(0)


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="バージョンを表示して終了する",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """loopscribe CLI。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _make_console() -> Console:
    return Console(highlight=False)


def _print_settings_warnings(console: Console, settings: Settings) -> None:
    for message in settings.warnings:
        console.print(warning_text(message), soft_wrap=True)


def resolve_model(console: Console, model: ModelName | None) -> str:
    """使うモデル名を決める。優先順位は CLIオプション > 設定ファイル > 組み込みの既定。

    設定ファイルの問題は警告として出し、その項目は無視する。
    """
    settings = load_settings()
    _print_settings_warnings(console, settings)
    if model is not None:
        return model.value
    return settings.value_of(DEFAULT_MODEL_KEY)


def _require_windows(console: Console) -> None:
    if sys.platform != "win32":
        console.print("[red]エラー:[/red] 音声取得は Windows でのみ利用できます。")
        raise typer.Exit(1)


def _load_wasapi():
    """wasapi を遅延 import する。未実装・非Windows向け依存欠落時は FatalStartupError。"""
    try:
        from loopscribe.audio import wasapi
    except ImportError as exc:
        raise FatalStartupError(
            "WASAPI ループバック取得が利用できません"
            f"(pyaudiowpatch の導入、または wasapi 実装を確認してください): {exc}"
        ) from exc
    return wasapi


def resolve_output_path(console: Console, output_dir: Path, stem: str, suffix: str) -> Path:
    """出力先のパスを決める。同名のファイルがあれば連番を付けて警告する。"""
    path = unique_output_path(output_dir, stem, suffix)
    if path.name != f"{stem}{suffix}":
        console.print(
            warning_text(f"{stem}{suffix} は既にあるため、{path.name} に保存します。"),
            soft_wrap=True,
        )
    return path


@dataclass(frozen=True)
class OutputTarget:
    """出力ファイルの作成先。

    `requested` は連番を付ける前のパス、`path` は連番を付けて、作成する予定のパス。
    """

    requested: Path
    path: Path


def _resolve_target(console: Console, requested: Path) -> OutputTarget:
    """`requested` と同名のファイルがあれば連番を付けて、作成先を決める。"""
    path = resolve_output_path(console, requested.parent, requested.stem, requested.suffix)
    return OutputTarget(requested, path)


def _create_output_file[T](
    console: Console,
    target: OutputTarget | Path,
    create: Callable[[Path], T],
    describe_error: Callable[[Path, OSError], Text],
) -> tuple[T, Path] | None:
    """`create` で出力ファイルを新規作成し、作ったものとパスを返す。

    `target` がパスの場合は、ここで作成先を決める。
    `create` は、ファイルが既にあれば `FileExistsError` を出すこと。
    作成先を決めた後に同名のファイルが作られていたら、元の名前から連番を付け直す。
    作れなければ、実際に作ろうとしたパスでエラーを出して None。
    """
    if isinstance(target, OutputTarget):
        requested, path = target.requested, target.path
    else:
        requested = path = target
    try:
        if not isinstance(target, OutputTarget):
            path = _resolve_target(console, requested).path
        announced = path
        path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                return create(path), path
            except FileExistsError:
                path = _resolve_target(console, requested).path
                # 連番の無い名前に戻る場合は resolve_output_path が警告しないので、ここで知らせる
                if path == requested and path != announced:
                    console.print(
                        warning_text(f"保存先を {announced.name} から {path.name} に変更します。"),
                        soft_wrap=True,
                    )
    except OSError as exc:
        console.print(describe_error(path, exc), soft_wrap=True)
        return None


def _output_error_text(path: Path, exc: OSError) -> Text:
    return error_text(f"出力先に書き込めません: {path}: {exc}")


def _check_writable(console: Console, path: Path) -> None:
    """`path` に書き込めることを確かめる。確認用のファイルを消せなければ警告する。"""
    if not check_output_writable(path):
        console.print(
            warning_text(f"確認用の空のファイルを削除できませんでした: {path}"), soft_wrap=True
        )


def _resolve_writable_output(
    console: Console, output_dir: Path, stem: str, suffix: str
) -> OutputTarget:
    """出力先を決めて、書き込めることを確かめる。書き込めなければ終了コード1。"""
    requested = output_dir / f"{stem}{suffix}"
    path = requested
    try:
        target = _resolve_target(console, requested)
        path = target.path
        _check_writable(console, path)
    except OSError as exc:
        console.print(_output_error_text(path, exc), soft_wrap=True)
        raise typer.Exit(1) from exc
    return target


def _resolve_named_output(
    console: Console,
    output_dir: Path,
    output_name: str | None,
    suffix: str,
    *,
    name_format: str = OUTPUT_NAME_FORMAT,
) -> OutputTarget | None:
    """`-n` の名前を検査し、出力先を決める。不正な名前や書き込めない出力先は終了コード1。

    未指定なら、書き込めることだけを確かめて None を返す(名前は開始時刻から後で作る)。
    """
    if output_name is None:
        path = output_dir / f"{datetime.now().strftime(name_format)}{suffix}"
        try:
            _check_writable(console, path)
        except OSError as exc:
            console.print(_output_error_text(path, exc), soft_wrap=True)
            raise typer.Exit(1) from exc
        return None
    try:
        stem = normalize_output_name(output_name)
    except InvalidOutputNameError as exc:
        console.print(error_text(exc), soft_wrap=True)
        raise typer.Exit(1) from exc
    return _resolve_writable_output(console, output_dir, stem, suffix)


def _open_loopback_source(console: Console, device: str | None) -> LoopbackSource:
    """WASAPI ループバックの取得元を作り、デバイスの選択の警告を出す。失敗したら終了コード1。"""
    try:
        wasapi = _load_wasapi()
        source = wasapi.open_loopback_source(device)
    except FatalStartupError as exc:
        console.print(error_text(exc), soft_wrap=True)
        if "デバイス" in str(exc):
            console.print("`loopscribe devices` で一覧を確認してください。")
        raise typer.Exit(1) from exc
    except Exception as exc:
        console.print(error_text(f"音声デバイスの開始に失敗しました: {exc}"), soft_wrap=True)
        console.print("`loopscribe devices` で一覧を確認してください。")
        raise typer.Exit(1) from exc
    for message in source.warnings:
        console.print(warning_text(message), soft_wrap=True)
    return source


def _print_device(console: Console, device_label: str | None) -> None:
    if device_label is not None:
        # デバイス名の角括弧などを、書式として解釈させない
        console.print(Text(f"デバイス: {device_label}"), soft_wrap=True)


def _open_source(console: Console, source: AudioSource) -> bool:
    """音声の取得を始める。開けなければエラーを出して False。

    出力ファイルの作成と開始の表示より前に呼ぶ(開けない場合に、空のファイルを残さないため)。
    """
    try:
        source.open()
    except Exception as exc:
        console.print(error_text(exc), soft_wrap=True)
        console.print("`loopscribe devices` で一覧を確認してください。")
        return False
    return True


@contextlib.contextmanager
def _handle_sigint(
    console: Console,
    stop: threading.Event,
    *,
    first_message: str,
    on_force_exit: Callable[[], None] | None = None,
    interrupt: threading.Event | None = None,
) -> Generator[None]:
    """Ctrl+C 1回目で `stop` をセットする。

    2回目は `on_force_exit` を呼んで、終了コード130で即時終了する。
    `interrupt` は、`stop` が他の理由でセットされる場合に、Ctrl+C を区別するためにセットする。
    表示に失敗しても、停止の処理は続ける。
    """
    interrupt_count = 0

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal interrupt_count
        interrupt_count += 1
        if interrupt_count == 1:
            # 表示の失敗や待ちに影響されないように、停止の指示を先に出す
            if interrupt is not None:
                interrupt.set()
            stop.set()
            with contextlib.suppress(*OUTPUT_ERRORS):
                console.print(f"\n停止信号を受け取りました。{first_message}")
            return
        with contextlib.suppress(*OUTPUT_ERRORS):
            console.print("\n2回目の停止信号です。直ちに終了します。")
        if on_force_exit is not None:
            with contextlib.suppress(Exception):
                on_force_exit()
        # os._exit では rich の終了処理が動かないので、隠したカーソルをここで戻す
        with contextlib.suppress(*OUTPUT_ERRORS):
            console.show_cursor(True)
        os._exit(130)

    previous = signal.signal(signal.SIGINT, _on_sigint)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _announce_download(console: Console, spec: ModelSpec) -> None:
    """モデルが未取得なら、取得を始めることを知らせる(取得中は何も表示されないため)。"""
    try:
        available = spec.is_available()
    except OSError:
        # キャッシュを読めない場合のエラーは、この後の `ensure` が出す
        return
    if not available:
        console.print(
            Text(
                f"モデル '{spec.repo_id}' が未取得のため、取得を始めます"
                "(完了まで時間がかかることがあります)..."
            ),
            soft_wrap=True,
        )


def _load_transcriber(console: Console, model_name: str) -> tuple[ModelSpec, Transcriber] | None:
    """モデルを取得して読み込む。取得できなければエラーを出して None。"""
    try:
        spec = get_model(model_name)
        _announce_download(console, spec)
        model_path = spec.ensure()
    except (ValueError, ModelUnavailableError) as exc:
        console.print(error_text(exc), soft_wrap=True)
        return None

    try:
        with model_loading_status(console, model_name=spec.repo_id):
            try:
                transcriber = spec.load(model_path)
            except MemoryError as exc:
                raise ModelLoadError(
                    f"メモリが足りないため、モデル '{spec.repo_id}' を読み込めません"
                ) from exc
            except Exception as exc:
                # 壊れたファイルで出る例外の型は、ライブラリごとに違う
                raise ModelLoadError(
                    f"モデル '{spec.repo_id}' を読み込めません: {exc}\n"
                    f"{cache_reset_hint(model_path)}"
                ) from exc
    except ModelLoadError as exc:
        console.print(error_text(exc), soft_wrap=True)
        return None
    return spec, transcriber


def run_transcription(
    source: AudioSource,
    *,
    console: Console,
    output_dir: Path,
    model_name: str = DEFAULT_MODEL,
    output: OutputTarget | None = None,
    device_label: str | None = None,
    stop_event: threading.Event | None = None,
    name_format: str = OUTPUT_NAME_FORMAT,
) -> int:
    """システム音声の AudioSource から文字起こしを実行する(`start`)。

    `output` は起動時に決めた txt の作成先。
    未指定なら、開始時刻から `name_format` で作り、`output_dir` に置く。
    """
    stop = stop_event if stop_event is not None else threading.Event()

    # 失敗してどこで抜けても、ソースと txt を閉じる(二重に閉じてもよい)
    with contextlib.closing(source):
        loaded = _load_transcriber(console, model_name)
        if loaded is None:
            return 1
        spec, transcriber = loaded
        # モデルの読み込み中の音声は録らないので、読み込んだ後に開く
        if not _open_source(console, source):
            return 1

        started_at = datetime.now()
        default_path = output_dir / (f"{started_at.strftime(name_format)}{TRANSCRIPT_SUFFIX}")
        created = _create_output_file(
            console,
            output or default_path,
            lambda path: TxtSink(path, started_at=started_at, model_name=spec.repo_id),
            _output_error_text,
        )
        if created is None:
            return 1
        txt_sink, txt_path = created

        sink = MultiSink([ConsoleSink(console), txt_sink])
        with (
            contextlib.closing(txt_sink),
            _handle_sigint(
                console,
                stop,
                first_message="録音を止め、残りを処理します...",
                on_force_exit=sink.close,
            ),
        ):
            console.print(f"録音を開始します ({started_at.strftime('%Y-%m-%d %H:%M:%S')})")
            _print_device(console, device_label)
            console.print(Text(f"出力: {txt_path}"), soft_wrap=True)

            progress = PipelineProgress()
            with ProgressReporter(console) as reporter:
                pipeline = TranscriptionPipeline(
                    source,
                    transcriber,
                    sink,
                    stop_event=stop,
                    console=console,
                    progress=progress,
                    reporter=reporter,
                )
                return pipeline.run()


def run_file_transcription(
    source: WavFileSource,
    *,
    console: Console,
    input_path: Path,
    output: OutputTarget,
    model_name: str = DEFAULT_MODEL,
    stop_event: threading.Event | None = None,
    read_ahead_seconds: float = FILE_READ_AHEAD_SECONDS,
) -> int:
    """wav ファイルを文字起こしする(`transcribe`)。

    Ctrl+C 1回目で、処理中のチャンクを終えてそこまでを出力し、終了コード130を返す。
    """
    stop = stop_event if stop_event is not None else threading.Event()
    # 失敗してどこで抜けても、ソースと txt を閉じる(二重に閉じてもよい)
    with contextlib.closing(source):
        total_seconds = source.duration_seconds

        loaded = _load_transcriber(console, model_name)
        if loaded is None:
            return 1
        spec, transcriber = loaded

        started_at = datetime.now()
        created = _create_output_file(
            console,
            output,
            lambda path: TxtSink(
                path,
                started_at=started_at,
                model_name=spec.repo_id,
                input_name=input_path.name,
            ),
            _output_error_text,
        )
        if created is None:
            return 1
        txt_sink, _ = created
        sink = MultiSink([ConsoleSink(console), txt_sink])
        user_interrupt = threading.Event()
        with (
            contextlib.closing(txt_sink),
            _handle_sigint(
                console,
                stop,
                first_message="処理中のチャンクを終えて終了します...",
                on_force_exit=sink.close,
                interrupt=user_interrupt,
            ),
        ):
            console.print(f"文字起こしを開始します ({started_at.strftime('%Y-%m-%d %H:%M:%S')})")
            console.print(
                Text(f"入力: {input_path} (音声 {format_duration(total_seconds)})"), soft_wrap=True
            )
            console.print(Text(f"出力: {txt_sink.path}"), soft_wrap=True)

            progress = PipelineProgress()
            with ProgressReporter(console, total_seconds=total_seconds) as reporter:
                pipeline = TranscriptionPipeline(
                    source,
                    transcriber,
                    sink,
                    stop_event=stop,
                    interrupt_event=user_interrupt,
                    console=console,
                    lag_warn_seconds=0.0,
                    buffer_warn_mb=math.inf,
                    read_ahead_seconds=read_ahead_seconds,
                    process_backlog_on_stop=False,
                    progress=progress,
                    reporter=reporter,
                )
                code = pipeline.run()
                interrupted = code == 0 and stop.is_set()
                short_seconds = source.short_read_seconds
                if short_seconds is not None:
                    # 途中で切れた wav は、中断や失敗で終わる場合も、読めた長さを上限にする。
                    # リサンプル後の長さは、丸めでヘッダの長さに届くことがある
                    reporter.update(min(progress.processed_seconds, short_seconds), total_seconds)
                elif code == 0 and not interrupted:
                    reporter.update(total_seconds, total_seconds)

            if short_seconds is not None:
                # 時刻の表示は秒未満を切り捨てるので、不足分も示す
                missing = total_seconds - short_seconds
                missing_text = f"{missing:.1f}秒" if missing >= 0.1 else "0.1秒未満"
                warning = warning_text(
                    "wav がヘッダの長さより短いため、結果が欠けている可能性があります"
                    f"(ヘッダ {format_duration(total_seconds)} / "
                    f"実際の音声 {format_duration(short_seconds)} / 不足 {missing_text}): "
                    f"{input_path}"
                )
                print_safely(console, warning, plain=warning.plain)

            processed = format_duration(progress.processed_seconds)
            amount = f"処理済み {processed} / 音声 {format_duration(total_seconds)}"
            if interrupted:
                message = f"中断しました({amount}): {txt_sink.path}"
                code = 130
            elif code != 0:
                message = (
                    f"失敗したため、結果が欠けている可能性があります({amount}): {txt_sink.path}"
                )
            else:
                message = f"文字起こしを終了しました: {txt_sink.path}"
            print_safely(console, Text(message), plain=message)
            return code


def run_recording(
    source: AudioSource,
    *,
    console: Console,
    output_dir: Path,
    output: OutputTarget | None = None,
    device_label: str | None = None,
    stop_event: threading.Event | None = None,
    name_format: str = OUTPUT_NAME_FORMAT,
) -> int:
    """AudioSource を wav に録音する。

    `output` は起動時に決めた wav の作成先。
    未指定なら、開始時刻から `name_format` で作り、`output_dir` に置く。
    """
    stop = stop_event if stop_event is not None else threading.Event()

    # 失敗してどこで抜けても、ソースを閉じる(二重に閉じてもよい)
    with contextlib.closing(source):
        if not _open_source(console, source):
            return 1

        started_at = datetime.now()
        default_path = output_dir / (f"{started_at.strftime(name_format)}{RECORDING_SUFFIX}")
        created = _create_output_file(
            console,
            output or default_path,
            WavWriter,
            lambda _path, exc: error_text(f"wav を作成できません: {exc}"),
        )
        if created is None:
            return 1
        writer, wav_path = created

        with _handle_sigint(console, stop, first_message="録音を止め、ファイルを確定します..."):
            console.print(f"録音を開始します ({started_at.strftime('%Y-%m-%d %H:%M:%S')})")
            _print_device(console, device_label)
            console.print(Text(f"出力: {wav_path}"), soft_wrap=True)

            with RecordingReporter(console) as reporter:
                recorder = Recorder(
                    source, writer, stop_event=stop, console=console, reporter=reporter
                )
                code = recorder.run()
            message = f"録音を終了しました: {wav_path}"
            print_safely(console, Text(message), plain=message)
            return code


@app.command("download-model")
def download_model_cmd(model: ModelOption = None) -> None:
    """モデルを事前に取得する。"""
    console = _make_console()
    spec = get_model(resolve_model(console, model))
    console.print(Text(f"モデルを取得します: {spec.repo_id}"), soft_wrap=True)
    try:
        path = spec.download()
    except ModelUnavailableError as exc:
        console.print(error_text(exc), soft_wrap=True)
        raise typer.Exit(1) from exc
    console.print(Text(f"取得完了: {path}"), soft_wrap=True)


@app.command("devices")
def devices_cmd() -> None:
    """WASAPI の出力デバイス(ループバック対象)を一覧表示する。"""
    console = _make_console()
    _require_windows(console)
    try:
        wasapi = _load_wasapi()
        devices = wasapi.list_output_devices()
        wasapi.print_device_list(devices, console=console)
    except FatalStartupError as exc:
        console.print(error_text(exc), soft_wrap=True)
        raise typer.Exit(1) from exc
    except Exception as exc:
        console.print(error_text(f"デバイス一覧の取得に失敗しました: {exc}"), soft_wrap=True)
        raise typer.Exit(1) from exc


def _show_settings(console: Console, settings: Settings) -> None:
    """設定ファイルの場所と、各項目の現在値・既定値を表示する。"""
    try:
        exists = stat.S_ISREG(settings.path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        exists = False
    except OSError:
        # 権限が無いなどで有無が分からないときは、付けない(理由は下の警告に出る)
        exists = True
    missing = "" if exists else "(未作成)"
    console.print(Text(f"設定ファイル: {settings.path}{missing}"), soft_wrap=True)
    _print_settings_warnings(console, settings)
    for item in ITEMS:
        source = "設定ファイル" if item.key in settings.values else "既定"
        value = settings.value_of(item.key)
        console.print(
            Text(f"{item.key} = {value}  (出所: {source} / 既定値: {item.default})"), soft_wrap=True
        )
        console.print(Text(f"    {item.description}"), soft_wrap=True)


@app.command("config")
def config_cmd(
    assignment: Annotated[
        str | None,
        typer.Argument(
            metavar="[項目名=値]",
            help="項目を更新する。値を空にすると既定に戻す。省略時は設定を表示する",
            show_default=False,
        ),
    ] = None,
) -> None:
    """設定ファイルの項目と値を表示する。`項目名=値` で更新する。

    手で書いたコメントは、更新するとファイルから消える。
    """
    console = _make_console()
    path = config_path()
    if assignment is None:
        _show_settings(console, load_settings(path))
        return

    key, sep, value = assignment.partition("=")
    if not sep:
        console.print(
            error_text(f"`項目名=値` の形式で指定してください: {assignment}"), soft_wrap=True
        )
        raise typer.Exit(1)
    key = key.strip()
    value = value.strip()
    try:
        write_item(path, key, value or None)
    except ConfigError as exc:
        console.print(error_text(exc), soft_wrap=True)
        raise typer.Exit(1) from exc
    if value:
        console.print(Text(f"更新しました: {key} = {value}({path})"), soft_wrap=True)
    else:
        console.print(Text(f"{key} を既定に戻しました({path})"), soft_wrap=True)


@app.command("start")
def start_cmd(
    device: DeviceOption = None,
    output_dir: OutputDirOption = Path("."),
    output_name: OutputNameOption = None,
    model: ModelOption = None,
) -> None:
    """システム音声の取得と文字起こしを開始する。"""
    console = _make_console()
    _require_windows(console)
    model_name = resolve_model(console, model)
    output = _resolve_named_output(console, output_dir, output_name, TRANSCRIPT_SUFFIX)
    source = _open_loopback_source(console, device)
    code = run_transcription(
        source,
        console=console,
        output_dir=output_dir,
        model_name=model_name,
        output=output,
        device_label=source.device_label,
    )
    raise typer.Exit(code)


@app.command("transcribe")
def transcribe_cmd(
    filename: Annotated[
        Path,
        typer.Argument(
            help="文字起こしする wav ファイル(16bit PCM)", metavar="FILENAME", show_default=False
        ),
    ],
    output_dir: OutputDirOption = Path("."),
    output_name: Annotated[
        str | None,
        typer.Option(
            "-n",
            "--output-name",
            help=(
                "出力ファイルの名前(拡張子なし。末尾の .txt / .wav は取り除く)。"
                "同名のファイルがあれば _2, _3 … を付ける。既定: 入力ファイル名"
            ),
        ),
    ] = None,
    model: ModelOption = None,
) -> None:
    """wav ファイル(16bit PCM)を文字起こしする。"""
    console = _make_console()
    model_name = resolve_model(console, model)
    # Path.is_file() は、Python 3.14 では権限がないなどの理由でも False を返すので使わない
    try:
        found = stat.S_ISREG(filename.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        found = False
    except OSError as exc:
        console.print(error_text(f"wav を読み込めません: {filename}: {exc}"), soft_wrap=True)
        raise typer.Exit(1) from exc
    if not found:
        console.print(error_text(f"入力ファイルがありません: {filename}"), soft_wrap=True)
        raise typer.Exit(1)
    try:
        source = WavFileSource(filename)
    except (wave.Error, EOFError, ValueError, OSError, RuntimeError) as exc:
        # 壊れたチャンクでは、wave がメッセージのない RuntimeError を出す
        reason = str(exc) or "ファイルが壊れています"
        console.print(error_text(f"wav を読み込めません: {filename}: {reason}"), soft_wrap=True)
        raise typer.Exit(1) from exc

    try:
        if output_name is None:
            output = _resolve_writable_output(console, output_dir, filename.stem, TRANSCRIPT_SUFFIX)
        else:
            output = _resolve_named_output(console, output_dir, output_name, TRANSCRIPT_SUFFIX)
    except typer.Exit:
        source.close()
        raise
    assert output is not None

    code = run_file_transcription(
        source,
        console=console,
        input_path=filename,
        output=output,
        model_name=model_name,
    )
    raise typer.Exit(code)


@app.command("record")
def record_cmd(
    device: DeviceOption = None,
    output_dir: OutputDirOption = Path("."),
    output_name: OutputNameOption = None,
) -> None:
    """システム音声を wav(16kHz・モノラル・16bit PCM)に録音する。文字起こしはしない。"""
    console = _make_console()
    _require_windows(console)
    output = _resolve_named_output(console, output_dir, output_name, RECORDING_SUFFIX)
    source = _open_loopback_source(console, device)
    code = run_recording(
        source,
        console=console,
        output_dir=output_dir,
        output=output,
        device_label=source.device_label,
    )
    raise typer.Exit(code)
