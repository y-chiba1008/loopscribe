"""モデル検証スクリプトの単体テスト(モデルもネットワークも使わない)。"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any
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


@pytest.mark.parametrize(
    "option",
    [["--runs", "0"], ["--runs", "-1"], ["--seconds", "0"], ["--seconds", "-5"]]
    + [["--seconds", "nan"]],
)
def test_non_positive_values_are_rejected(option: list[str]) -> None:
    with pytest.raises(SystemExit):
        bench_models.parse_args(["sample.wav", *option])


def test_json_path_is_checked_before_measurement(tmp_path: Path) -> None:
    file = tmp_path / "file"
    file.write_text("", encoding="utf-8")
    for path in (tmp_path, file / "result.json", file / "sub" / "result.json"):
        with pytest.raises(SystemExit):
            bench_models.parse_args(["sample.wav", "--json", str(path)])

    bench_models.parse_args(["sample.wav", "--json", str(tmp_path / "new" / "result.json")])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("audio_name", "other"),
        ("seconds", 60.0),
        ("compute_type", "float32"),
        ("chunk_seconds", 20),
        ("overlap_seconds", 5),
        ("assign", "start"),
    ],
)
def test_file_stem_differs_by_input_and_condition(field: str, value: Any) -> None:
    base = bench_models.Result(
        model="small",
        cpu_threads=4,
        beam_size=1,
        vad=True,
        load_sec=1.0,
        audio_sec=1.0,
        run_secs=[1.0],
        rtf_mean=1.0,
        rtf_min=1.0,
        rtf_max=1.0,
        peak_rss_mb=1.0,
        cer=None,
        verdict="",
        text_head="",
        audio_name="sample",
    )

    assert dataclasses.replace(base, **{field: value}).file_stem != base.file_stem


@pytest.mark.parametrize(
    "option",
    [["--overlap-seconds", "-3"], ["--overlap-seconds", "30"], ["--chunk-seconds", "0"]],
)
def test_invalid_overlap_is_rejected(option: list[str]) -> None:
    with pytest.raises(SystemExit):
        bench_models.parse_args(["sample.wav", *option])


def test_ensure_writable_keeps_files(tmp_path: Path) -> None:
    new = tmp_path / "sub" / "new.json"
    bench_models.ensure_writable(new)
    assert not new.exists()

    existing = tmp_path / "existing.json"
    existing.write_text("old", encoding="utf-8")
    bench_models.ensure_writable(existing)
    assert existing.read_text(encoding="utf-8") == "old"


def test_unwritable_json_fails_before_measurement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with patch.object(bench_models, "ensure_writable", side_effect=PermissionError("denied")):
        assert bench_models.main(["sample.wav", "--json", str(tmp_path / "r.json")]) == 1
    assert "--json" in capsys.readouterr().err
