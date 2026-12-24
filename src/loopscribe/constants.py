"""モデルに依存しない設定値の定数。CLIオプションにはせず、ここに集約する。

推論パラメータはモデルごとに `loopscribe.models` の各ファイルで定義する。
"""

import os

# 物理コア数の目安(論理コア数の半分)。論理コア数ぶん使うより速い
CPU_THREADS = max(1, (os.cpu_count() or 2) // 2)
LANGUAGE = "ja"

SAMPLE_RATE = 16_000
CHUNK_SECONDS = 30.0
OVERLAP_SECONDS = 3.0
MIN_TAIL_SECONDS = 1.0

# AudioBuffer が1ブロックに保持するサンプル数(10秒分)
BUFFER_BLOCK_SAMPLES = SAMPLE_RATE * 10

# WASAPI ループバックのコールバックバッファ長(フレーム数)
WASAPI_FRAMES_PER_BUFFER = 512
# キュー待ちのタイムアウト(ストリーム停止検知用)
WASAPI_QUEUE_POLL_SECONDS = 0.2
# close() の後始末(ストリームの停止など)がこの秒数で終わらなければ、待たずに反復を終える
WASAPI_CLOSE_TIMEOUT_SECONDS = 2.0
# オーバーフローの警告は、この秒数に1回までにする
OVERFLOW_WARN_INTERVAL_SECONDS = 60.0

LAG_WARN_SECONDS = 600.0
BUFFER_WARN_MB = 2048.0
UI_REFRESH_SECONDS = 0.5
SIGNAL_POLL_SECONDS = 0.2
# transcribe: ファイルの先読みの上限(未処理の音声がこの秒数を超えたら読み込みを待たせる)。
# CHUNK_SECONDS 以上にすること
FILE_READ_AHEAD_SECONDS = 2 * CHUNK_SECONDS
# record: この秒数ぶん溜まるごとに wav へ書いて flush する
RECORD_FLUSH_SECONDS = 1.0

# `-n/--output-name` 未指定時の出力名(拡張子なし)。拡張子はコマンドが付ける
OUTPUT_NAME_FORMAT = "loopscribe_%Y%m%d_%H%M%S"
TRANSCRIPT_SUFFIX = ".txt"
RECORDING_SUFFIX = ".wav"
# `-n/--output-name` の末尾にあれば取り除く拡張子
OUTPUT_NAME_STRIP_SUFFIXES = (".txt", ".wav")
OUTPUT_ENCODING = "utf-8"
