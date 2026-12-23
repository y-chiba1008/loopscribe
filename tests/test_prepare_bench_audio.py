"""検証用音声の作成スクリプトの単体テスト(ネットワークなし)。"""

from __future__ import annotations

import re
from unittest.mock import patch

import pytest
from scripts import prepare_bench_audio


def test_dataset_is_loaded_at_pinned_revision() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", prepare_bench_audio.DATASET_REVISION)

    with (
        patch.object(prepare_bench_audio, "load_dataset", side_effect=RuntimeError) as mock_load,
        pytest.raises(RuntimeError),
    ):
        prepare_bench_audio.collect(1.0)

    assert mock_load.call_args.kwargs["revision"] == prepare_bench_audio.DATASET_REVISION
