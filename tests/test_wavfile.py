"""WavFileSource の単体テスト。"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from loopscribe.audio.wavfile import WavFileSource


def _write_pcm16_wav(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int,
    channels: int,
) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm_i16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.reshape(-1).tobytes())


def test_wavfile_source_reads_blocks(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    rate = 16_000
    n = rate * 2
    mono = (0.25 * np.sin(2 * np.pi * 440 * np.arange(n) / rate)).astype(np.float32)
    _write_pcm16_wav(path, mono, sample_rate=rate, channels=1)

    source = WavFileSource(path, block_frames=1000)
    assert source.sample_rate == rate
    assert source.channels == 1
    blocks = list(source)
    source.close()
    assert len(blocks) >= 2
    joined = np.concatenate([b[:, 0] for b in blocks])
    assert joined.shape[0] == n
    # int16 量子化誤差(書き込み *32767 / 読み込み /32768)
    assert np.max(np.abs(joined - mono)) < 2 / 32768


def test_wavfile_source_close_during_iteration_stops_cleanly(tmp_path: Path) -> None:
    """反復中に close しても例外にならず、以降のブロックは返さない。"""
    path = tmp_path / "long.wav"
    rate = 16_000
    _write_pcm16_wav(path, np.zeros(rate * 2, dtype=np.float32), sample_rate=rate, channels=1)

    source = WavFileSource(path, block_frames=1000)
    it = iter(source)
    next(it)
    source.close()
    assert list(it) == []


def test_wavfile_source_duration_from_header(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    rate = 48_000
    stereo = np.zeros(rate * 3 * 2, dtype=np.float32)
    _write_pcm16_wav(path, stereo, sample_rate=rate, channels=2)

    source = WavFileSource(path)
    assert source.duration_seconds == pytest.approx(3.0)
    source.close()


def test_wavfile_source_rejects_non_pcm16(tmp_path: Path) -> None:
    path = tmp_path / "bad.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(b"\x00" * 800)

    with pytest.raises(ValueError, match="16bit"):
        WavFileSource(path)


def test_wavfile_source_closed_before_iteration_ends_cleanly(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(b"\x00\x00" * 100)
    source = WavFileSource(path)

    source.close()

    assert list(source) == []


@pytest.mark.parametrize(("channels", "cut_bytes"), [(1, 0), (1, 1), (2, 2), (2, 3)])
def test_wavfile_source_reports_truncated_file(
    tmp_path: Path, channels: int, cut_bytes: int
) -> None:
    """途中で切れた wav は、完全なフレームだけを返して、読めた長さを知らせる。"""
    path = tmp_path / "cut.wav"
    rate = 16_000
    zeros = np.zeros(rate * 5 * channels, dtype=np.float32)
    _write_pcm16_wav(path, zeros, sample_rate=rate, channels=channels)
    # ヘッダ(44バイト)は5秒のまま、データを2秒と半端なバイトだけ残す
    with path.open("r+b") as f:
        f.truncate(44 + rate * 2 * channels * 2 + cut_bytes)

    source = WavFileSource(path)
    frames = sum(len(block) for block in source)
    source.close()

    assert frames == rate * 2
    assert source.short_read_seconds == pytest.approx(2.0)


def test_wavfile_source_complete_file_is_not_short(tmp_path: Path) -> None:
    path = tmp_path / "full.wav"
    _write_pcm16_wav(path, np.zeros(16_000, dtype=np.float32), sample_rate=16_000, channels=1)

    source = WavFileSource(path)
    list(source)
    source.close()

    assert source.short_read_seconds is None


def test_wavfile_source_unknown_length_is_not_short(tmp_path: Path) -> None:
    """data チャンクのサイズが仮の値なら、短いとは扱わない。"""
    path = tmp_path / "piped.wav"
    _write_pcm16_wav(path, np.zeros(16_000, dtype=np.float32), sample_rate=16_000, channels=1)
    # RIFF(4〜8バイト目)と data(40〜44バイト目)のサイズを仮の値にする
    with path.open("r+b") as f:
        for offset in (4, 40):
            f.seek(offset)
            f.write(b"\xff\xff\xff\xff")

    source = WavFileSource(path)
    frames = sum(len(block) for block in source)
    source.close()

    assert frames == 16_000
    assert source.short_read_seconds is None
