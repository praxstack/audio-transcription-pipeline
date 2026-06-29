# Usage

## Install

```bash
pip install -e .
# diarization extras (pyannote + torch) are heavy — install only if you run the diarize stage:
pip install -e ".[diarization]"
```

Requires **Python 3.11+** and **ffmpeg** on your `PATH`.

## CLI

The `atp` command exposes the file-in/file-out stages as subcommands:

```bash
atp --version
atp --help
```

### 1. prepare — normalise media to 16 kHz mono WAV

```bash
atp prepare recording.mp4 out/audio.wav
```

### 2. chunk — split into fixed-length windows

```bash
atp chunk out/audio.wav out/chunks --seconds 60
```

### 3. diarize — label speakers locally (pyannote)

```bash
export HF_TOKEN=...        # HuggingFace token for the pyannote model
atp diarize out/audio.wav out/turns.json --hf-token "$HF_TOKEN" --cache-dir .cache
```

## Programmatic use

The `humanize`, `translate`, and `report` stages are importable and designed to be chained
into your own orchestration around the diarized turns:

```python
from audio_transcription_pipeline.stages import humanize, translate, report
```

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full data flow and each stage's
inputs/outputs.

## End-to-end helper

`scripts/transcribe-sample.sh` shows a prepare → chunk → diarize sequence wired together for
a single input file. It is a starting point for your own orchestration, not a turnkey product:

```bash
./scripts/transcribe-sample.sh recording.mp4 out/
```

## AWS Bedrock access

The `humanize` and `translate` stages call AWS Bedrock. Provide credentials via
`AWS_BEARER_TOKEN_BEDROCK`, an `AWS_PROFILE`, or the standard AWS credential chain, and set
your region. No keys are stored in this repo — see [CONFIGURATION.md](./CONFIGURATION.md).
