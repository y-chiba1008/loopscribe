# loopscribe

Windowsで再生中の音声(システム音声)を、**ローカルで日本語に文字起こし**するCLIツールです。
GPU不要・従量課金なし。音声は外部に送信されません(通信はモデルのダウンロード時のみ)。

## 特徴

- WASAPIループバックで、再生中の音声をそのまま取得(Windowsのみ)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) + Whisper `small` で日本語を文字起こし(CPU / int8)。
  `--model kotoba` で、より高精度な [kotoba-whisper](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-faster) に切り替えられる
- 約30秒ごとにまとめて処理(リアルタイム性より、低スペックPCでの安定動作を優先)
- 結果をコンソールとtxtファイル(タイムスタンプ付き)に出力
- 進捗(処理済み時間 / 録音時間)をプログレスバーで表示
- 文字起こしが遅れても音声は破棄しない(メモリに保持して順に処理)

## 動作環境

| 項目 | 内容 |
|---|---|
| OS | Windows(実行時)。開発はWSL2でも可 |
| Python | 3.13以降 |
| 想定PC | Core i5-8350U 相当(4コア8スレッド)、RAM 8GB、GPUなし |

## インストール

```powershell
# Windows側で実行
uv tool install git+https://github.com/y-chiba1008/loopscribe
loopscribe download-model   # 省略可。未取得なら start 時に自動で取得される
loopscribe download-model --model kotoba   # kotoba-whisper を使う場合(約1.5GB)
```

## 使い方

```powershell
loopscribe devices                       # ループバック対象の出力デバイス一覧
loopscribe start                         # 既定の出力デバイスの音声を文字起こし(Ctrl+Cで停止)
loopscribe start --device "Speakers"     # デバイスを指定(番号または名前の一部)
loopscribe start -o D:\notes             # txtの保存先(既定: カレントディレクトリ)
loopscribe start -n meeting              # ファイル名を指定(meeting.txt。同名があれば meeting_2.txt …)
loopscribe start --model kotoba          # kotoba-whisper で文字起こし(既定: small)
loopscribe record -n meeting             # 文字起こしせずに録音だけする(meeting.wav。16kHz・モノラル、1時間で約115MB)
loopscribe transcribe meeting.wav        # wav ファイルを文字起こし(meeting.txt に出力)
loopscribe transcribe meeting.wav --model kotoba -o D:\notes -n meeting_kotoba
loopscribe config                       # 設定ファイルの場所と、項目の現在値を表示
loopscribe config default-model=kotoba  # 既定のモデルを kotoba にする(--model 省略時に使う)
loopscribe config default-model=        # 既定に戻す(small)
```

`record` は `--device` / `-o` / `-n` を `start` と同じように指定できます。Ctrl+C を1回押すと、録音を止めてファイルを確定します。

`transcribe` は 16bit PCM の wav を文字起こしします(サンプルレート・チャンネル数は問いません。`record` の wav はそのまま読めます)。
低スペックPCで `kotoba` を使いたいときは、`record` で録音しておき、余裕があるときに `transcribe --model kotoba` で処理できます。
`-n` の既定は入力ファイル名です。音声の取得をしないので、Windows以外(WSLなど)でも動きます。
Ctrl+C を1回押すと、処理中のチャンクを終えてそこまでを出力し、終了します(終了コード130)。

| `--model` | 特徴 |
|---|---|
| `small`(既定) | 速い。想定PC(i5-8350U)でも遅れずに処理できる(RTF 約0.3) |
| `kotoba` | 精度が高い(文字誤り率が small より約15〜25%低い)が遅い。6コアのPCでも RTF 約0.8〜1.0、想定PCでは処理が遅れ続ける。RAMも多く使う |

推論の細かいパラメータは、モデルごとに固定値を用意しています(オプションでは変えられません)。

`--model` の既定は、設定ファイルの `default-model` で変えられます(優先順位は `--model` > 設定ファイル > `small`)。
設定ファイルの場所は、Windows では `%APPDATA%\loopscribe\config.toml`、それ以外では `$XDG_CONFIG_HOME/loopscribe/config.toml` です(環境変数 `LOOPSCRIBE_CONFIG` で変えられます)。`loopscribe config` で更新すると、手で書いたコメントは消えます。

- `start` は、Ctrl+C を1回押すと録音を止め、未処理の音声を最後まで処理してから終了します。
  もう一度押すと、その場で中断します。
- 出力例:

  ```
  [00:00:12] こんにちは、今日は…
  [00:00:41] 次の話題ですが…
  ```

チャンク長などの設定値はCLIオプションではなく、`src/loopscribe/constants.py` で定義します。

## 開発

```bash
uv sync                  # 依存を取得(WSLでも可。Windows専用のpyaudiowpatchは自動でスキップされる)
uv run pytest            # 通常のテスト(実モデルを使う slow は除外)
uv run pytest -m slow    # 実モデルを使うテスト(重い)
uv run ruff check . && uv run ruff format --check .
```

開発は **WSL2、音声取得の最終確認だけWindows** という進め方を想定しています。

- コア部分(チャンク処理・文字起こし・出力・CLI)は、サンプルwavを入力にしてWSLで開発・テストできます。
- ループバック取得は、Windows実機で確認が必要です。GitHubにpushし、Windows側で
  `uv tool install --reinstall git+https://github.com/y-chiba1008/loopscribe` を実行して確認します。
- リポジトリは WSL側(`~/`配下)に置いてください。`/mnt/c` 配下はファイルI/Oが遅く、仮想環境も壊れやすいです。
- WSL2のメモリ上限(既定は物理メモリの約半分)が足りない場合は、`%UserProfile%\.wslconfig` で調整します。

## モデル検証

モデルを追加するときや、推論パラメータを見直すときは、サンプル音声で処理速度(RTF)・メモリ・精度(CER)を測ります。
`scripts/bench_models.py` は、アプリ本体と同じ条件(30秒チャンク + 3秒の重なり)で処理します。

```bash
# サンプルを作る(ReazonSpeech。出力は scripts/data/ で、Git には含めない)
uv run scripts/prepare_bench_audio.py

# kotoba を測る前に、モデルを取得して設定を修正する(修正しないと推論中に異常終了する)
uv run loopscribe download-model --model kotoba

# 段階1: モデルごとに、本番と同じ推論方法で測る
uv run scripts/bench_models.py scripts/data/sample.wav --reference scripts/data/sample.txt \
    --models small
uv run scripts/bench_models.py scripts/data/sample.wav --reference scripts/data/sample.txt \
    --models kotoba-tech/kotoba-whisper-v2.0-faster \
    --batch-sizes 1 --whisper-chunk-length 15 --batched-timestamps

# 段階2: 有力なモデルに絞り、段階1のコマンドに条件を足して振る(例: kotoba の beam_size とスレッド数)
uv run scripts/bench_models.py scripts/data/sample.wav --reference scripts/data/sample.txt \
    --models kotoba-tech/kotoba-whisper-v2.0-faster \
    --batch-sizes 1 --whisper-chunk-length 15 --batched-timestamps \
    --beam-sizes 1 5 --threads 4 8 --json result.json
```

- サンプルは、ReazonSpeech の先頭から作った 1〜3分程度・16bit PCM の wav です。
  生成した音声とテキストはローカル専用です。リポジトリには含めません。
- 取得の前に、ブラウザで [ReazonSpeech の利用条件](https://huggingface.co/datasets/reazon-research/reazonspeech) へ同意してください。
  未ログインなら、スクリプトがブラウザログインを始めます。
- 計測中は他の重い処理を止めてください(ノートPCは熱でクロックが下がりやすいです)。
- RTFが1.0を超えると、録音1時間あたり `(RTF − 1) × 60` 分ずつ処理が遅れます。判断基準は設計資料の「モデル検証」を参照してください。

## ドキュメント

- [`docs/requirements-and-design.md`](docs/requirements-and-design.md): 要件・設計資料(実装担当への引継ぎ)
- [`AGENTS.md`](AGENTS.md): コーディングエージェント向けの作業ルール
