"""model の単体テスト(ネットワークなし)。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from loopscribe.errors import ModelUnavailableError
from loopscribe.model import cache_reset_hint, download_model, ensure_model, is_model_available


def test_is_model_available_true() -> None:
    with patch(
        "loopscribe.model._fw_download_model",
        return_value="/cache/model",
    ) as mock_dl:
        assert is_model_available("small") is True
        mock_dl.assert_called_once_with(
            "small", local_files_only=True, cache_dir=None, revision=None
        )


def test_is_model_available_false_when_missing() -> None:
    with patch(
        "loopscribe.model._fw_download_model",
        side_effect=LocalEntryNotFoundError("missing"),
    ):
        assert is_model_available("tiny") is False


def test_is_model_available_false_on_invalid_name() -> None:
    with patch(
        "loopscribe.model._fw_download_model",
        side_effect=ValueError("Invalid model size"),
    ):
        assert is_model_available("no-such-model") is False


def test_download_model_returns_path() -> None:
    with patch(
        "loopscribe.model._fw_download_model",
        return_value="/cache/downloaded",
    ) as mock_dl:
        path = download_model("small", cache_dir=Path("/tmp/cache"))
        assert path == Path("/cache/downloaded")
        mock_dl.assert_called_once_with(
            "small",
            local_files_only=False,
            cache_dir="/tmp/cache",
            revision=None,
        )


def test_download_model_wraps_failure() -> None:
    with (
        patch(
            "loopscribe.model._fw_download_model",
            side_effect=RuntimeError("network down"),
        ),
        pytest.raises(ModelUnavailableError, match="取得に失敗"),
    ):
        download_model("small")


def test_ensure_model_uses_cache_when_present() -> None:
    with patch(
        "loopscribe.model._fw_download_model",
        return_value="/cache/hit",
    ) as mock_dl:
        path = ensure_model("small")
        assert path == Path("/cache/hit")
        mock_dl.assert_called_once_with(
            "small", local_files_only=True, cache_dir=None, revision=None
        )


def test_ensure_model_downloads_when_missing() -> None:
    def side_effect(
        name: str, *, local_files_only: bool, cache_dir: str | None, revision: str | None
    ):
        if local_files_only:
            raise LocalEntryNotFoundError("missing")
        return "/cache/new"

    with patch("loopscribe.model._fw_download_model", side_effect=side_effect):
        path = ensure_model("small")
        assert path == Path("/cache/new")


def test_ensure_model_passes_revision_to_download() -> None:
    with patch(
        "loopscribe.model._fw_download_model",
        side_effect=[LocalEntryNotFoundError("missing"), "/cache/new"],
    ) as mock_dl:
        ensure_model("org/model", revision="abc123")
    assert [c.kwargs["revision"] for c in mock_dl.call_args_list] == ["abc123", "abc123"]


def test_is_model_available_checks_pinned_revision_in_cache(tmp_path: Path) -> None:
    """faster-whisper の実装を通し、指定したコミットのキャッシュだけを使うことを確認する。"""
    cached = "a" * 40
    repo_dir = tmp_path / "models--org--model"
    (repo_dir / "snapshots" / cached).mkdir(parents=True)
    (repo_dir / "snapshots" / cached / "config.json").write_text("{}", encoding="utf-8")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(cached, encoding="utf-8")

    assert is_model_available("org/model", revision=cached, cache_dir=tmp_path) is True
    assert is_model_available("org/model", revision="b" * 40, cache_dir=tmp_path) is False


def test_ensure_model_converts_cache_permission_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr("loopscribe.model._fw_download_model", _raise)
    with pytest.raises(ModelUnavailableError, match="キャッシュを読めません"):
        ensure_model("small")


def test_cache_reset_hint_points_to_model_folder() -> None:
    model_folder = Path("hub") / "models--x--y"
    hint = cache_reset_hint(model_folder / "snapshots" / "abc")
    assert hint.endswith(f": {model_folder}")
