import json
from pathlib import Path
from unittest.mock import patch

from audio_transcription_pipeline.stages.diarize import run_diarization


def test_run_diarization_cached(tmp_path: Path):
    out = tmp_path / "diarization.json"
    out.write_text(json.dumps([{"start": 0, "end": 1, "speaker": "SPEAKER_00"}]))
    # Should return cached value without calling diarize_segments
    with patch("audio_transcription_pipeline.stages.diarize.diarize_segments_live") as live:
        result = run_diarization(
            prepared_wav=tmp_path / "x.wav", out_json=out, hf_token="x", cache_dir=tmp_path
        )
    live.assert_not_called()
    assert result == [{"start": 0, "end": 1, "speaker": "SPEAKER_00"}]


def test_run_diarization_calls_live_when_no_cache(tmp_path: Path):
    out = tmp_path / "diarization.json"
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"x")
    turns = [{"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"}]
    with patch(
        "audio_transcription_pipeline.stages.diarize.diarize_segments_live", return_value=turns
    ) as live:
        result = run_diarization(prepared_wav=wav, out_json=out, hf_token="tok", cache_dir=tmp_path)
    live.assert_called_once()
    assert result == turns
    assert json.loads(out.read_text()) == turns
