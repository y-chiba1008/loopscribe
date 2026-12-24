#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   # 1.2.0 未満の download_model は revision(取得するコミットの指定)を受け取れない
#   "faster-whisper>=1.2.0",
#   # 1.2.1 は av.open(metadata_errors=...) を渡す。PyAV 19 で引数が削除され、
#   # 修正は未リリース(master の PR #1495)なので 19 未満に固定する。
#   "av>=11,<19",
#   # prepare_model が直接 import する。0.25.0 未満には LocalEntryNotFoundError が無い
#   "huggingface_hub>=0.25.0",
#   "psutil>=6.0",
# ]
# ///
"""モデル検証用スクリプト。

faster-whisper(CPU / int8)で、モデルごとの処理速度(RTF)・ピークメモリ・精度(CER)を測る。
引数を付けなければ、アプリ本体と同じ条件(30秒チャンク + 3秒の重なり + 重複除去と、モデルごとの
推論方法)で処理するので、結果はそのまま本番の見積もりに使える。
kotoba-whisper は、本体と同じコミットを取得し、Hugging Face のキャッシュの config.json の
alignment_heads を修正してから読み込む。

使い方 (WSL / Windows どちらでも動く。依存は PEP 723 のメタデータで自動解決される):

    # 最小: 既定の2モデル(kotoba-whisper と small)を比較
    uv run scripts/bench_models.py sample.wav

    # 正解テキストがあれば CER も出す。条件を振る例
    uv run scripts/bench_models.py sample.wav --reference sample.txt \\
        --beam-sizes 1 5 --threads 4 8 --runs 3 --json result.json

    # VADの有無を比べる(kotoba-whisper の推論方法はVADが前提なので small だけ)
    uv run scripts/bench_models.py sample.wav --models small --vad on off

    # 誤りの内訳を調べる例: 差分を表示し、全文を保存する。
    # transcribe(chunk_length=...) は未指定(none)と15秒を比べる
    uv run scripts/bench_models.py sample.wav --reference sample.txt \\
        --whisper-chunk-length none 15 --show-diff --save-text scripts/data/results

サンプル音声の目安: 1〜3分程度、16bit PCM の wav、普段文字起こししたい音声に近いもの。
RTF = 処理にかかった時間 / 音声の長さ。1.0を超えると実時間に追いつかない(遅延が累積する)。
正解テキストは1行1発話。CERの内訳(置換・削除・挿入)と差分は、この行単位で表示する。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import psutil

if TYPE_CHECKING:
    import numpy as np
    from faster_whisper import WhisperModel

SAMPLE_RATE = 16_000
LANGUAGE = "ja"

# このスクリプトは単体で動かすので、kotoba-whisper の値は
# 本体(loopscribe/models/kotoba.py)の写しを持つ。一致は tests/test_bench_models.py で確認する
KOTOBA_REPO_ID = "kotoba-tech/kotoba-whisper-v2.0-faster"
KOTOBA_REVISION = "f44edd35eaeb2274e85ac7b31fb2c6f59ff1c4bc"
KOTOBA_ALIGNMENT_HEADS = [[1, head] for head in range(20)]
DEFAULT_MODELS = [KOTOBA_REPO_ID, "small"]


@dataclass(frozen=True)
class InferenceDefaults:
    """引数を指定しないときの推論方法。本体のモデルごとの推論に合わせる。"""

    batch_size: int | None = None
    whisper_chunk_length: int | None = None
    batched_timestamps: bool = False


MODEL_DEFAULTS = {
    KOTOBA_REPO_ID: InferenceDefaults(
        batch_size=1, whisper_chunk_length=15, batched_timestamps=True
    ),
}


# ---------------------------------------------------------------- モデルの準備


def fix_alignment_heads(model_dir: Path) -> None:
    """kotoba-whisper の config.json の alignment_heads を、本体と同じ値に書き換える。

    配布のままでは、word_timestamps=True の推論で ctranslate2 が異常終了する。
    HFキャッシュの config.json は blobs/ へのシンボリックリンクのことがあるので、
    一時ファイルに書いて os.replace で置き換え、リンク先の実体には触らない。
    """
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("alignment_heads") == KOTOBA_ALIGNMENT_HEADS:
        return
    config["alignment_heads"] = KOTOBA_ALIGNMENT_HEADS
    mode = config_path.stat().st_mode & 0o777
    fd, tmp_name = tempfile.mkstemp(dir=model_dir, prefix=".config.", suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        # mkstemp は 0600 で作るので、元のファイルの権限に戻す
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, config_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def prepare_model(model_name: str) -> str:
    """WhisperModel に渡すモデル名またはパスを返す。

    kotoba-whisper は、固定したコミットを取得し(取得済みならネットワークを使わない)、
    設定を修正したローカルパスを返す。ほかのモデルは名前をそのまま返す。
    """
    if model_name != KOTOBA_REPO_ID:
        return model_name
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = download_model(model_name, local_files_only=True, revision=KOTOBA_REVISION)
    except LocalEntryNotFoundError:
        # download_model は進捗を表示しないので、止まって見えないように知らせる
        print(f"[download] {model_name} を取得します(時間がかかります) ...", flush=True)
        path = download_model(model_name, revision=KOTOBA_REVISION)
    fix_alignment_heads(Path(path))
    return path


# ---------------------------------------------------------------- 計算ユーティリティ


def make_chunks(total: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    """サンプル数 total を、長さ chunk・重なり overlap のチャンク区間[(start, end)]に分割する。"""
    if chunk <= overlap:
        raise ValueError("chunk は overlap より大きくすること")
    step = chunk - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + chunk, total)
        spans.append((start, end))
        if end >= total:
            break
        start += step
    return spans


def normalize_for_cer(text: str) -> str:
    """CER用の正規化: NFKC・小文字化し、空白と句読点・記号を除く。"""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if not (ch.isspace() or unicodedata.category(ch)[0] in "PSZ"))


def normalize_reference(reference: str) -> list[str]:
    """正解テキストを、1行1発話として行ごとに正規化する(空行は除く)。"""
    lines = (normalize_for_cer(line) for line in reference.splitlines())
    return [line for line in lines if line]


# 編集操作: "=" 一致、"S" 置換、"D" 削除(正解にあるが認識にない)、"I" 挿入(認識にだけある)
Op = tuple[str, str, str]  # (操作, 正解の文字, 認識の文字)


def align(ref: str, hyp: str) -> list[Op]:
    """レーベンシュタイン距離のDP表をバックトレースし、編集操作の列を返す。

    DP表を丸ごと持つので、メモリも O(len(ref) × len(hyp))。数千文字程度までを想定。
    """
    n, m = len(ref), len(hyp)
    dp = [list(range(m + 1))]
    for i in range(1, n + 1):
        prev = dp[-1]
        cur = [i] + [0] * m
        r = ref[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != hyp[j - 1]))
        dp.append(cur)

    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


@dataclass
class Score:
    """CERの内訳。S + D + I がレーベンシュタイン距離に等しい。"""

    ref_chars: int
    hyp_chars: int
    substitutions: int
    deletions: int
    insertions: int

    @classmethod
    def from_ops(cls, ops: list[Op]) -> Score:
        count = {"=": 0, "S": 0, "D": 0, "I": 0}
        for op, _r, _h in ops:
            count[op] += 1
        return cls(
            ref_chars=count["="] + count["S"] + count["D"],
            hyp_chars=count["="] + count["S"] + count["I"],
            substitutions=count["S"],
            deletions=count["D"],
            insertions=count["I"],
        )

    def rate(self, n: int) -> float:
        return n / max(self.ref_chars, 1)

    @property
    def cer(self) -> float:
        return self.rate(self.substitutions + self.deletions + self.insertions)

    @property
    def length_ratio(self) -> float:
        """認識 / 正解 の文字数比。0.8未満なら削除が多い、1.2超なら挿入が多い目安。"""
        return self.hyp_chars / max(self.ref_chars, 1)


def render_diff(ops: list[Op], ref_lines: list[str]) -> list[str]:
    """編集操作の列を、正解の発話ごとに1行の差分にする。

    表記: 一致はそのまま、[正解→認識] 置換、[-正解] 削除、[+認識] 挿入。
    連続する誤りは1つの括弧にまとめる。各行の先頭に、発話番号とその発話のS/D/Iを付ける。
    発話の境目にある挿入は、前の発話に含める。
    """
    ends: list[int] = []
    pos = 0
    for line in ref_lines:
        pos += len(line)
        ends.append(pos)

    rendered: list[str] = []
    body: list[str] = []
    pending_ref: list[str] = []
    pending_hyp: list[str] = []
    counts = {"S": 0, "D": 0, "I": 0}
    line_index = 0
    ref_pos = 0

    def flush_pending() -> None:
        r, h = "".join(pending_ref), "".join(pending_hyp)
        if r and h:
            body.append(f"[{r}→{h}]")
        elif r:
            body.append(f"[-{r}]")
        elif h:
            body.append(f"[+{h}]")
        pending_ref.clear()
        pending_hyp.clear()

    def close_line() -> None:
        flush_pending()
        rendered.append(
            f"{line_index + 1:>3} [S{counts['S']} D{counts['D']} I{counts['I']}] {''.join(body)}"
        )
        body.clear()
        for key in counts:
            counts[key] = 0

    for op, r, h in ops:
        if op != "I":
            while line_index < len(ends) - 1 and ref_pos >= ends[line_index]:
                close_line()
                line_index += 1
            ref_pos += 1
        if op == "=":
            flush_pending()
            body.append(r)
            continue
        counts[op] += 1
        pending_ref.append(r)
        pending_hyp.append(h)
    close_line()
    return rendered


def verdict(rtf: float) -> str:
    """RTFの目安。遅延は無制限に許容する方針なので、RTF>1でも即不採用にはしない。"""
    if rtf <= 0.7:
        return "余裕あり"
    if rtf <= 1.0:
        return "可(遅延は増えない)"
    return f"遅延が累積(録音1時間あたり約{(rtf - 1) * 60:.0f}分遅れ)"


class PeakMemory:
    """with ブロック中の、このプロセスのRSSのピークを一定間隔でサンプリングして記録する。"""

    def __init__(self, interval: float = 0.05) -> None:
        self._proc = psutil.Process()
        self._interval = interval
        self._stop = threading.Event()
        self._peak = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._peak = max(self._peak, self._proc.memory_info().rss)
            self._stop.wait(self._interval)

    def __enter__(self) -> PeakMemory:
        self._peak = self._proc.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._proc.memory_info().rss)

    @property
    def peak_mb(self) -> float:
        return self._peak / 1024**2


# ---------------------------------------------------------------- 文字起こし


def transcribe_all(
    model: WhisperModel,
    audio: np.ndarray,  # float32 / 16kHz / モノラル
    spans: list[tuple[int, int]],
    *,
    beam_size: int,
    vad: bool,
    overlap_sec: float,
    whisper_chunk_length: int | None = None,
    assign: str = "word",
    batch_size: int | None = None,
    batched_timestamps: bool = False,
) -> tuple[float, list[str]]:
    """全チャンクを順に文字起こしし、(推論にかかった合計秒, 重複除去後のセグメント本文) を返す。

    whisper_chunk_length は transcribe(chunk_length=...) に渡す。
    batch_size を指定すると、BatchedInferencePipeline で推論する。チャンク内をVADで無音の位置で
    区切り、whisper_chunk_length 秒以下のクリップごとに推論するので、固定長のウィンドウで
    発話の途中を切らない(vad=True が必要)。BatchedInferencePipeline は既定で時刻トークンを
    出さずにデコードする。batched_timestamps=True で時刻トークンありにする。

    重複除去: チャンクkの担当範囲は [s_k + O/2, s_{k+1} + O/2)
    (先頭チャンクの下限は0、最終チャンクの上限は無限大)。
    - assign="word"(本番と同じ。設計資料§6.6): word_timestamps=True で推論し、
      絶対開始時刻が担当範囲に入る語だけを採用する。語が無いセグメントは開始時刻で判定する。
    - assign="start"(旧方式): セグメントの開始時刻が担当範囲に入るセグメントを採用する。
    """
    word_timestamps = assign == "word"
    if batch_size is None:
        transcribe = model.transcribe
        extra: dict[str, Any] = {}
    else:
        if not vad:
            raise ValueError("batch_size を指定するときは vad=True にすること")
        from faster_whisper import BatchedInferencePipeline

        transcribe = BatchedInferencePipeline(model).transcribe
        extra = {"batch_size": batch_size, "without_timestamps": not batched_timestamps}
    elapsed = 0.0
    kept: list[str] = []
    last = len(spans) - 1
    for k, (a, b) in enumerate(spans):
        lo = 0.0 if k == 0 else spans[k][0] / SAMPLE_RATE + overlap_sec / 2
        hi = float("inf") if k == last else spans[k + 1][0] / SAMPLE_RATE + overlap_sec / 2
        t0 = time.perf_counter()
        segments, _info = transcribe(
            audio[a:b],
            language=LANGUAGE,
            beam_size=beam_size,
            vad_filter=vad,
            condition_on_previous_text=False,
            chunk_length=whisper_chunk_length,
            word_timestamps=word_timestamps,
            **extra,
        )
        segs = list(segments)  # ジェネレータを消費するまでが推論時間
        elapsed += time.perf_counter() - t0
        offset = a / SAMPLE_RATE
        for seg in segs:
            if word_timestamps and seg.words:
                text = "".join(w.word for w in seg.words if lo <= offset + w.start < hi).strip()
                if text:
                    kept.append(text)
            elif lo <= offset + seg.start < hi:
                kept.append(seg.text.strip())
    return elapsed, kept


@dataclass
class Result:
    model: str
    cpu_threads: int
    beam_size: int
    vad: bool
    load_sec: float
    audio_sec: float
    run_secs: list[float]
    rtf_mean: float
    rtf_min: float
    rtf_max: float
    peak_rss_mb: float
    cer: float | None
    verdict: str
    text_head: str
    whisper_chunk_length: int | None = None
    assign: str = "word"
    batch_size: int | None = None
    batched_timestamps: bool = False
    audio_name: str = ""
    seconds: float | None = None
    compute_type: str = "int8"
    chunk_seconds: int = 30
    overlap_seconds: int = 3
    ref_chars: int | None = None
    hyp_chars: int | None = None
    substitutions: int | None = None
    deletions: int | None = None
    insertions: int | None = None
    substitution_rate: float | None = None
    deletion_rate: float | None = None
    insertion_rate: float | None = None
    length_ratio: float | None = None

    @property
    def label(self) -> str:
        wcl = "none" if self.whisper_chunk_length is None else self.whisper_chunk_length
        batch = "" if self.batch_size is None else f" batch={self.batch_size}"
        if self.batched_timestamps:
            batch += " ts"
        return (
            f"{self.model} thr={self.cpu_threads} beam={self.beam_size} "
            f"vad={'on' if self.vad else 'off'} wcl={wcl}{batch}"
        )

    @property
    def file_stem(self) -> str:
        wcl = "none" if self.whisper_chunk_length is None else self.whisper_chunk_length
        model = self.model.replace("/", "__")
        batch = "" if self.batch_size is None else f"_batch{self.batch_size}"
        if self.batched_timestamps:
            batch += "_ts"
        seconds = "" if self.seconds is None else f"_sec{self.seconds:g}"
        return (
            f"{self.audio_name}{seconds}_{model}_{self.compute_type}"
            f"_thr{self.cpu_threads}_beam{self.beam_size}"
            f"_vad{'on' if self.vad else 'off'}_wcl{wcl}{batch}"
            f"_L{self.chunk_seconds}_O{self.overlap_seconds}_{self.assign}"
        )


def input_key(path: Path) -> str:
    """ファイル名に使う、入力の識別子。同じ名前で中身の違うファイルを区別する。"""
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return f"{path.stem}_{digest[:8]}"


def ensure_writable(path: Path) -> None:
    """path に書き込めることを確かめる(親ディレクトリは作る)。既存のファイルは変えない。

    書き込めなければ OSError を送出する。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = os.path.lexists(path)
    with path.open("a"):
        pass
    if not existed:
        path.unlink()


def save_texts(
    directory: Path,
    result: Result,
    segments: list[str],
    hyp_norm: str,
    diff_lines: list[str] | None,
) -> None:
    """条件ごとに、認識結果の全文(1行1セグメント)・正規化後の認識・差分を保存する。"""
    stem = result.file_stem
    (directory / f"{stem}.hyp.txt").write_text("\n".join(segments) + "\n", encoding="utf-8")
    (directory / f"{stem}.hyp.norm.txt").write_text(hyp_norm + "\n", encoding="utf-8")
    if diff_lines is not None:
        (directory / f"{stem}.diff.txt").write_text("\n".join(diff_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- CLI


def resolve_inference(
    args: argparse.Namespace, model_name: str
) -> tuple[list[int | None], list[int | None], bool]:
    """(batch_size の条件, chunk_length の条件, 時刻トークンの有無) をモデルごとに決める。

    指定された引数はそのまま使い(none の指定を含む)、指定の無いものはモデルごとの既定にする。
    """
    defaults = MODEL_DEFAULTS.get(model_name, InferenceDefaults())
    batch_sizes = [defaults.batch_size] if args.batch_sizes is None else args.batch_sizes
    chunk_lengths = (
        [defaults.whisper_chunk_length]
        if args.whisper_chunk_length is None
        else args.whisper_chunk_length
    )
    timestamps = (
        defaults.batched_timestamps if args.batched_timestamps is None else args.batched_timestamps
    )
    return batch_sizes, chunk_lengths, timestamps


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # 本体の constants.CPU_THREADS と同じ式(論理コア数の半分)
    default_threads = max(1, (os.cpu_count() or 2) // 2)
    p = argparse.ArgumentParser(description="faster-whisper のCPU性能(RTF/メモリ/CER)を測る")
    p.add_argument("audio", help="サンプル音声(wav など)")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="モデル名またはHFのrepo id")
    p.add_argument("--threads", nargs="+", type=int, default=[default_threads], help="cpu_threads")
    p.add_argument("--beam-sizes", nargs="+", type=int, default=[1], help="beam_size")
    p.add_argument("--vad", nargs="+", choices=["on", "off"], default=["on"], help="VADの有無")
    p.add_argument("--compute-type", default="int8", help="既定: int8")
    p.add_argument("--chunk-seconds", type=int, default=30)
    p.add_argument("--overlap-seconds", type=int, default=3)
    p.add_argument(
        "--assign",
        choices=["word", "start"],
        default="word",
        help="重複除去で担当を決める基準。word は語ごとの開始時刻(本番と同じ、既定)、"
        "start はセグメントの開始時刻(旧方式)",
    )
    p.add_argument(
        "--runs", type=parse_positive_int, default=3, help="条件ごとの計測回数(ウォームアップ除く)"
    )
    p.add_argument("--seconds", type=parse_positive_float, help="音声の先頭N秒だけを使う")
    p.add_argument("--reference", help="正解テキスト(UTF-8)。指定するとCERを計算する")
    p.add_argument(
        "--whisper-chunk-length",
        nargs="+",
        type=parse_optional_int,
        metavar="N",
        help="transcribe(chunk_length=N) に渡す秒数。none はモデルの標準の長さ。"
        "複数指定で比較する。指定しなければ kotoba-whisper は 15、ほかは none",
    )
    p.add_argument(
        "--batch-sizes",
        nargs="+",
        type=parse_optional_int,
        metavar="N",
        help="BatchedInferencePipeline の batch_size。none は使わない(WhisperModel で"
        "固定長のウィンドウごとに推論する)。数値を指定すると、VADで区切ったクリップごとに推論する。"
        "指定しなければ kotoba-whisper は 1、ほかは none",
    )
    p.add_argument(
        "--batched-timestamps",
        action=argparse.BooleanOptionalAction,
        help="BatchedInferencePipeline で時刻トークンありにデコードする。"
        "指定しなければ kotoba-whisper はあり、ほかはなし",
    )
    p.add_argument("--json", help="結果をJSONで保存するパス(親ディレクトリは無ければ作る)")
    p.add_argument("--show-text", action="store_true", help="認識結果の先頭を表示する")
    p.add_argument(
        "--show-diff",
        action="store_true",
        help="正規化後の正解と認識の差分を、発話ごとに表示する(--reference が必要)",
    )
    p.add_argument(
        "--save-text",
        metavar="DIR",
        help="条件ごとに認識の全文・正規化後の正解と認識・差分を保存する"
        "(Git管理外の scripts/data/ の下を推奨)",
    )
    args = p.parse_args(argv)
    if args.show_diff and not args.reference:
        p.error("--show-diff には --reference が必要です")
    if not 0 <= args.overlap_seconds < args.chunk_seconds:
        p.error("--overlap-seconds は 0 以上、--chunk-seconds 未満にしてください")
    # 保存先の誤りは、全計測の後で失敗すると結果を失うので、先に止める
    if args.json:
        json_path = Path(args.json)
        if json_path.is_dir():
            p.error(f"--json にはファイルのパスを指定してください: {args.json}")
        if any(parent.exists() and not parent.is_dir() for parent in json_path.parents):
            p.error(f"--json の親ディレクトリを作れません: {args.json}")
    # BatchedInferencePipeline はVADが前提。途中で失敗すると計測済みの結果も失うので、先に止める
    if "off" in args.vad:
        for model_name in args.models:
            if any(batch is not None for batch in resolve_inference(args, model_name)[0]):
                p.error(
                    f"{model_name}: --vad off は BatchedInferencePipeline では使えません。"
                    "VADの有無を比べるには --models small を指定してください"
                )
    return args


def parse_optional_int(value: str) -> int | None:
    if value.lower() == "none":
        return None
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("正の整数か none を指定してください")
    return n


def parse_positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("正の整数を指定してください")
    return n


def parse_positive_float(value: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("正の数を指定してください")
    return x


def print_environment() -> None:
    import ctranslate2
    import faster_whisper

    print("== 環境 ==")
    print(f"python        : {sys.version.split()[0]} / {platform.platform()}")
    print(
        f"cpu           : 物理{psutil.cpu_count(logical=False)}コア / 論理{os.cpu_count()}スレッド"
    )
    print(f"ram           : {psutil.virtual_memory().total / 1024**3:.1f} GB")
    print(f"faster-whisper: {getattr(faster_whisper, '__version__', '?')}")
    print(f"ctranslate2   : {getattr(ctranslate2, '__version__', '?')}")
    print()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # 保存先に書き込めないと全計測の後で結果を失うので、先に確かめる
    if args.json:
        try:
            ensure_writable(Path(args.json))
        except OSError as e:
            print(f"--json の保存先に書き込めません: {e}", file=sys.stderr)
            return 1
    # 重い import は引数チェックの後に行う(--help を速くするため)
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    print_environment()

    # split_stereo を指定しないので、戻り値は1本の配列
    audio = cast("np.ndarray", decode_audio(args.audio, sampling_rate=SAMPLE_RATE))
    if args.seconds is not None:
        audio = audio[: int(args.seconds * SAMPLE_RATE)]
    audio_sec = len(audio) / SAMPLE_RATE
    spans = make_chunks(
        len(audio), args.chunk_seconds * SAMPLE_RATE, args.overlap_seconds * SAMPLE_RATE
    )
    ref_lines = (
        normalize_reference(Path(args.reference).read_text(encoding="utf-8"))
        if args.reference
        else None
    )
    audio_key = input_key(Path(args.audio))
    save_dir = Path(args.save_text) if args.save_text else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if ref_lines is not None:
            (save_dir / f"{input_key(Path(args.reference))}.reference.norm.txt").write_text(
                "\n".join(ref_lines) + "\n", encoding="utf-8"
            )
    print(
        f"音声: {audio_sec:.1f}秒 / チャンク: {len(spans)}個"
        f"({args.chunk_seconds}秒、重なり{args.overlap_seconds}秒、担当の基準: {args.assign})\n"
    )

    results: list[Result] = []
    diffs: list[list[str] | None] = []
    for model_name in args.models:
        batch_sizes, chunk_lengths, timestamps = resolve_inference(args, model_name)
        model_path = prepare_model(model_name)
        for threads in args.threads:
            print(
                f"[load] {model_name} (cpu_threads={threads}, {args.compute_type}) ...", flush=True
            )
            t0 = time.perf_counter()
            model = WhisperModel(
                model_path, device="cpu", compute_type=args.compute_type, cpu_threads=threads
            )
            load_sec = time.perf_counter() - t0
            print(f"[load] 完了 {load_sec:.1f}秒", flush=True)

            # transcribe(chunk_length=N) は feature_extractor に N を書き込んだまま残すので、
            # 未指定の条件でもモデル既定の値を明示的に渡して元に戻す
            default_wcl = model.feature_extractor.chunk_length
            warmed = False
            conditions = itertools.product(args.beam_sizes, args.vad, chunk_lengths, batch_sizes)
            for beam, vad_flag, wcl, batch in conditions:
                vad = vad_flag == "on"
                effective_wcl = default_wcl if wcl is None else wcl
                if not warmed:
                    print("[warmup] 先頭チャンクを1回処理(結果は捨てる)", flush=True)
                    a, b = spans[0]
                    list(
                        model.transcribe(
                            audio[a:b],
                            language=LANGUAGE,
                            beam_size=beam,
                            vad_filter=vad,
                            condition_on_previous_text=False,
                            chunk_length=effective_wcl,
                        )[0]
                    )
                    warmed = True

                label = f"beam={beam} vad={vad_flag} wcl={'none' if wcl is None else wcl}"
                if batch is not None:
                    label += f" batch={batch}"
                    if timestamps:
                        label += " ts"
                print(f"[run] {label} x{args.runs}", flush=True)
                run_secs: list[float] = []
                segments: list[str] = []
                with PeakMemory() as mem:
                    for i in range(args.runs):
                        elapsed, segments = transcribe_all(
                            model,
                            audio,
                            spans,
                            beam_size=beam,
                            vad=vad,
                            overlap_sec=args.overlap_seconds,
                            whisper_chunk_length=effective_wcl,
                            assign=args.assign,
                            batch_size=batch,
                            batched_timestamps=timestamps,
                        )
                        run_secs.append(elapsed)
                        print(
                            f"       #{i + 1}: {elapsed:.1f}秒 (RTF {elapsed / audio_sec:.2f})",
                            flush=True,
                        )

                text = "".join(segments)
                hyp_norm = normalize_for_cer(text)
                rtfs = [s / audio_sec for s in run_secs]
                rtf_mean = sum(rtfs) / len(rtfs)
                result = Result(
                    model=model_name,
                    cpu_threads=threads,
                    beam_size=beam,
                    vad=vad,
                    load_sec=load_sec,
                    audio_sec=audio_sec,
                    run_secs=run_secs,
                    rtf_mean=rtf_mean,
                    rtf_min=min(rtfs),
                    rtf_max=max(rtfs),
                    peak_rss_mb=mem.peak_mb,
                    cer=None,
                    verdict=verdict(rtf_mean),
                    text_head=text[:120],
                    whisper_chunk_length=wcl,
                    assign=args.assign,
                    batch_size=batch,
                    batched_timestamps=timestamps and batch is not None,
                    audio_name=audio_key,
                    seconds=args.seconds,
                    compute_type=args.compute_type,
                    chunk_seconds=args.chunk_seconds,
                    overlap_seconds=args.overlap_seconds,
                )
                diff_lines: list[str] | None = None
                if ref_lines is not None:
                    ops = align("".join(ref_lines), hyp_norm)
                    score = Score.from_ops(ops)
                    result.cer = score.cer
                    result.ref_chars = score.ref_chars
                    result.hyp_chars = score.hyp_chars
                    result.substitutions = score.substitutions
                    result.deletions = score.deletions
                    result.insertions = score.insertions
                    result.substitution_rate = score.rate(score.substitutions)
                    result.deletion_rate = score.rate(score.deletions)
                    result.insertion_rate = score.rate(score.insertions)
                    result.length_ratio = score.length_ratio
                    diff_lines = render_diff(ops, ref_lines)
                if save_dir is not None:
                    save_texts(save_dir, result, segments, hyp_norm, diff_lines)
                results.append(result)
                diffs.append(diff_lines)
            del model
            gc.collect()
            print()

    print("== 結果 ==")
    header = (
        f"{'model':<42} {'thr':>3} {'beam':>4} {'vad':>3} {'wcl':>4} {'batch':>5} {'load':>6} "
        f"{'RTF(平均)':>9} {'min-max':>11} {'RSS(MB)':>8} {'CER':>6} {'長さ比':>5}  判定"
    )
    print(header)
    for r in results:
        cer_s = f"{r.cer:.3f}" if r.cer is not None else "-"
        ratio_s = f"{r.length_ratio:.2f}" if r.length_ratio is not None else "-"
        wcl_s = "none" if r.whisper_chunk_length is None else str(r.whisper_chunk_length)
        batch_s = "-" if r.batch_size is None else str(r.batch_size)
        print(
            f"{r.model:<42} {r.cpu_threads:>3} {r.beam_size:>4} {'on' if r.vad else 'off':>3} "
            f"{wcl_s:>4} {batch_s:>5} {r.load_sec:>5.1f}s {r.rtf_mean:>9.2f} "
            f"{r.rtf_min:>5.2f}-{r.rtf_max:<5.2f} {r.peak_rss_mb:>8.0f} {cer_s:>6} "
            f"{ratio_s:>8}  {r.verdict}"
        )
        if r.cer is not None:
            print(
                f"    誤り: 置換 {r.substitutions} ({r.substitution_rate:.1%})"
                f" / 削除 {r.deletions} ({r.deletion_rate:.1%})"
                f" / 挿入 {r.insertions} ({r.insertion_rate:.1%})"
                f"  文字数: 正解 {r.ref_chars} / 認識 {r.hyp_chars}"
            )
        if args.show_text:
            print(f"    本文(先頭): {r.text_head}")
    print(
        "\n注: RSSはモデル常駐分を含むプロセス全体の概算。"
        "正確に比べるにはモデルごとに別プロセスで実行すること。"
    )
    if ref_lines is not None:
        print(
            "注: 削除は正解にあって認識にない文字(取りこぼし)、挿入は認識にだけある文字(幻覚など)。"
            "長さ比 = 認識 / 正解 の文字数。"
        )

    if args.show_diff:
        print("\n== 差分 ==")
        print("表記: [正解→認識] 置換、[-正解] 削除、[+認識] 挿入。行頭は発話番号とその発話のS/D/I")
        for r, diff_lines in zip(results, diffs, strict=True):
            print(f"\n-- {r.label} --")
            for line in diff_lines or []:
                print(line)

    if save_dir is not None:
        print(f"\n認識結果を保存しました: {save_dir}(Gitに含めないこと)")
    if args.json:
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSONを保存しました: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
