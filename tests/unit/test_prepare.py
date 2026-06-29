import subprocess
from pathlib import Path

from audio_transcription_pipeline.stages.prepare import prepare_audio


def test_prepare_audio_on_existing_wav(tmp_path: Path):
    # Generate a 3-second silent WAV via ffmpeg
    src = tmp_path / "src.wav"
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
            "anullsrc=r=44100:cl=stereo",
            "-t",
            "3",
            str(src),
        ],
        check=True,
    )
    prepared = tmp_path / "prepared.wav"
    prepare_audio(src, prepared)
    assert prepared.exists()
    # Verify 16kHz mono PCM
    info = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,codec_name",
            "-of",
            "default=noprint_wrappers=1",
            str(prepared),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "sample_rate=16000" in info
    assert "channels=1" in info
    assert "codec_name=pcm_s16le" in info
