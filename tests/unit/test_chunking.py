# tests/unit/test_chunking.py
import subprocess
from pathlib import Path

from audio_transcription_pipeline.stages.chunking import chunk_wav


def _make_wav(path: Path, seconds: float):
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            str(seconds),
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )


def test_chunk_wav_produces_expected_count(tmp_path: Path):
    src = tmp_path / "src.wav"
    _make_wav(src, 185)  # 185s with 60s chunks -> 4 chunks
    out_dir = tmp_path / "chunks"
    chunks = chunk_wav(src, out_dir, seconds=60)
    assert len(chunks) == 4
    assert (out_dir / "chunk_000.wav").exists()
    assert (out_dir / "chunk_003.wav").exists()


def test_chunk_wav_idempotent_on_match(tmp_path: Path):
    src = tmp_path / "src.wav"
    _make_wav(src, 120)
    out_dir = tmp_path / "chunks"
    chunks1 = chunk_wav(src, out_dir, seconds=60)
    mtime_before = (out_dir / "chunk_000.wav").stat().st_mtime
    chunks2 = chunk_wav(src, out_dir, seconds=60)
    assert chunks2 == chunks1
    # same mtime = skipped
    assert (out_dir / "chunk_000.wav").stat().st_mtime == mtime_before


def test_chunk_wav_reruns_if_count_mismatch(tmp_path: Path):
    src = tmp_path / "src.wav"
    _make_wav(src, 120)
    out_dir = tmp_path / "chunks"
    out_dir.mkdir()
    (out_dir / "chunk_000.wav").write_bytes(b"stale")  # wrong count (should be 2)
    chunks = chunk_wav(src, out_dir, seconds=60)
    assert len(chunks) == 2
    # stale was cleared
    assert (out_dir / "chunk_000.wav").stat().st_size > 5  # real wav now, bigger than 5 bytes
