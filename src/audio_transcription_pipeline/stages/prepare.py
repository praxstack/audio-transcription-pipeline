"""Stage 01: prepare input audio as 16kHz mono PCM WAV."""

from __future__ import annotations

import subprocess
from pathlib import Path


def prepare_audio(src: Path, dst: Path) -> None:
    """Transcode src (any ffmpeg-readable format) to 16kHz mono PCM WAV at dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )
