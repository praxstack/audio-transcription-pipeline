"""Stage 20: pyannote diarization wrapper. Reuses existing cli.diarize_segments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..manifests import write_atomic


def diarize_segments_live(wav: Path, hf_token: str, cache_dir: Path) -> list[dict[str, Any]]:
    """Wrapper so unit tests can patch it. Real impl defers to cli.diarize_segments."""
    from audio_transcription_pipeline.cli import diarize_segments

    return diarize_segments(
        input_path=wav,
        cache_dir=cache_dir,
        hf_token=hf_token,
        min_speakers=None,
        max_speakers=None,
        show_progress=False,
    )


def run_diarization(
    prepared_wav: Path,
    out_json: Path,
    hf_token: str,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    if out_json.exists() and out_json.stat().st_size > 0:
        return json.loads(out_json.read_text(encoding="utf-8"))
    turns = diarize_segments_live(prepared_wav, hf_token, cache_dir)
    write_atomic(out_json, json.dumps(turns, indent=2))
    return turns
