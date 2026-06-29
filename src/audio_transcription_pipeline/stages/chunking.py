"""Deterministic WAV chunking via ffmpeg segment."""

from __future__ import annotations

import subprocess
from math import ceil
from pathlib import Path


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def chunk_wav(src: Path, out_dir: Path, seconds: int = 60) -> list[Path]:
    """Split src into N-second chunks under out_dir. Idempotent on matching count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("chunk_*.wav"))
    dur = _probe_duration(src)
    expected = ceil(dur / seconds)
    if len(existing) == expected:
        return existing
    for p in existing:
        p.unlink()
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-f",
            "segment",
            "-segment_time",
            str(seconds),
            "-c:a",
            "copy",
            str(out_dir / "chunk_%03d.wav"),
        ],
        check=True,
    )
    return sorted(out_dir.glob("chunk_*.wav"))
