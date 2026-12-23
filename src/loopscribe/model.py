"""Whisper モデルの取得と未取得判定(モデルの種類に依存しない)。

model_name には faster-whisper のサイズ名(`small` など)か、Hugging Face の repo id を渡す。
revision には取得するコミットを渡す。None なら配布元の既定ブランチの最新を使う。
"""

from __future__ import annotations

from pathlib import Path

from faster_whisper.utils import download_model as _fw_download_model
from huggingface_hub.errors import LocalEntryNotFoundError

from loopscribe.errors import ModelUnavailableError


def is_model_available(
    model_name: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> bool:
    """ローカルキャッシュにモデルがあるか。ネットワークにはアクセスしない。"""
    try:
        _fw_download_model(
            model_name,
            local_files_only=True,
            cache_dir=_as_optional_str(cache_dir),
            revision=revision,
        )
    except LocalEntryNotFoundError:
        return False
    except ValueError:
        # 未知のモデル名など
        return False
    return True


def download_model(
    model_name: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """モデルを取得してローカルパスを返す。失敗時は ModelUnavailableError。"""
    try:
        path = _fw_download_model(
            model_name,
            local_files_only=False,
            cache_dir=_as_optional_str(cache_dir),
            revision=revision,
        )
    except Exception as exc:
        raise ModelUnavailableError(f"モデル '{model_name}' の取得に失敗しました: {exc}") from exc
    return Path(path)


def ensure_model(
    model_name: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """モデルのローカルパスを返す。未取得なら取得する。"""
    cache = _as_optional_str(cache_dir)
    try:
        path = _fw_download_model(
            model_name, local_files_only=True, cache_dir=cache, revision=revision
        )
        return Path(path)
    except LocalEntryNotFoundError:
        return download_model(model_name, revision=revision, cache_dir=cache_dir)
    except ValueError as exc:
        raise ModelUnavailableError(f"モデル '{model_name}' は無効です: {exc}") from exc
    except OSError as exc:
        # LocalEntryNotFoundError は OSError の一種なので、上で先に扱う
        raise ModelUnavailableError(
            f"モデル '{model_name}' のキャッシュを読めません: {exc}"
        ) from exc


def cache_reset_hint(model_dir: Path) -> str:
    """モデルが壊れているときの、取り直し方の案内。

    ファイルがあると取り直されないので、削除が必要。HFキャッシュの snapshots/ は blobs/ の実体を
    参照するので、snapshots/ だけでなくモデルのフォルダごと削除する。
    """
    target = model_dir.parent.parent if model_dir.parent.name == "snapshots" else model_dir
    return (
        "モデルのファイルが壊れている可能性があります(メモリ不足など、他の原因の場合もあります)。"
        f"壊れている場合は、次のフォルダを削除してから、もう一度実行すると取り直します: {target}"
    )


def _as_optional_str(path: str | Path | None) -> str | None:
    if path is None:
        return None
    return str(path)
