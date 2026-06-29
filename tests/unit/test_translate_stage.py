from pathlib import Path
from unittest.mock import MagicMock

from audio_transcription_pipeline.stages.translate import run_translate


def test_run_translate_writes_output(tmp_path: Path):
    human = tmp_path / "h.md"
    human.write_text("**SPEAKER_00 · 00:00:00**\nमैंने")
    mock_rt = MagicMock()
    mock_rt.converse.return_value = {
        "output": {"message": {"content": [{"text": "**SPEAKER_00 · 00:00:00**\nI"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5},
    }
    out = tmp_path / "en.md"
    run_translate(mock_rt, human_md=human, out_path=out)
    assert "I" in out.read_text()
