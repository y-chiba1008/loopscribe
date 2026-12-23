"""モデル検証スクリプトの単体テスト(モデルもネットワークも使わない)。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import call, patch

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from scripts import bench_models

from loopscribe.constants import CPU_THREADS
from loopscribe.models import kotoba

KOTOBA = bench_models.KOTOBA_REPO_ID


def test_kotoba_values_match_app() -> None:
    assert bench_models.KOTOBA_REPO_ID == kotoba.REPO_ID
    assert bench_models.KOTOBA_REVISION == kotoba.REVISION
    assert bench_models.KOTOBA_ALIGNMENT_HEADS == kotoba.ALIGNMENT_HEADS


def test_default_inference_matches_app() -> None:
    args = bench_models.parse_args(["sample.wav"])

    assert args.threads == [CPU_THREADS]
    assert args.beam_sizes == [kotoba.BEAM_SIZE]
    assert bench_models.resolve_inference(args, KOTOBA) == (
        [kotoba.BATCH_SIZE],
        [kotoba.CLIP_SECONDS],
        not kotoba.WITHOUT_TIMESTAMPS,
    )
    assert bench_models.resolve_inference(args, "small") == ([None], [None], False)


def test_explicit_inference_args_override_model_defaults() -> None:
    args = bench_models.parse_args(
        [
            "sample.wav",
            "--batch-sizes",
            "none",
            "--whisper-chunk-length",
            "none",
            "--no-batched-timestamps",
        ]
    )

    assert bench_models.resolve_inference(args, KOTOBA) == ([None], [None], False)


def test_vad_off_is_rejected_for_batched_inference(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        bench_models.parse_args(["sample.wav", "--vad", "on", "off"])
    err = capsys.readouterr().err
    assert KOTOBA in err
    assert "--models small" in err

    bench_models.parse_args(["sample.wav", "--models", "small", "--vad", "off"])
    bench_models.parse_args(["sample.wav", "--batch-sizes", "none", "--vad", "off"])


@pytest.mark.parametrize("cached", [True, False])
def test_prepare_model_pins_revision_and_fixes_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cached: bool
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"alignment_heads": [[7, 0]]}), encoding="utf-8")
    path = str(tmp_path)
    results = [path] if cached else [LocalEntryNotFoundError("未取得"), path]

    with patch("faster_whisper.utils.download_model", side_effect=results) as mock_download:
        assert bench_models.prepare_model(KOTOBA) == path

    revision = kotoba.REVISION
    expected = [call(KOTOBA, local_files_only=True, revision=revision)]
    if not cached:
        expected.append(call(KOTOBA, revision=revision))
    assert mock_download.call_args_list == expected
    assert ("[download]" in capsys.readouterr().out) is not cached
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["alignment_heads"] == kotoba.ALIGNMENT_HEADS


def test_prepare_model_keeps_other_model_names() -> None:
    assert bench_models.prepare_model("small") == "small"
