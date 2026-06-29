# Architecture

`audio-transcription-pipeline` is a sequence of small, independently-runnable **stages**.
Each stage reads files and writes files, so any stage can be run in isolation, cached, and
re-run after a failure without re-doing the whole pipeline.

```
 source.(mp4|m4a|wav|…)
        │
        ▼  prepare      ffmpeg → 16 kHz mono WAV
        ▼  chunk        split WAV into fixed-length windows for parallel ASR
        ▼  diarize      pyannote (local) → speaker-labelled turns (JSON)
        ▼  humanize     Bedrock: Voxtral ASR + Claude script-fix → clean Markdown
        ▼  translate    Bedrock: faithful English translation (optional)
        ▼  report        run summary (+ optional desktop notification)
```

## Design principles

1. **File-in / file-out stages.** Every stage takes input paths and produces output paths.
   This makes runs resumable and each stage independently testable.
2. **Local where it should be local, managed where it should be managed.** Speaker
   diarization (pyannote) runs on your machine; the accuracy-critical ASR and script-repair
   run on AWS Bedrock managed models.
3. **Domain-neutral.** No stage or prompt assumes a subject domain. Prompts (`prompts.py`)
   are written for generic spoken-conversation transcription.
4. **Deterministic + auditable.** `manifests.py` writes outputs atomically and records run
   manifests so a run can be inspected and re-driven.

## Module map

| Module | Responsibility |
|---|---|
| `cli.py` | Argparse entry point exposing `prepare`, `chunk`, `diarize` subcommands. |
| `prompts.py` | Generic ASR / humanize / translate prompt templates (versioned). |
| `bedrock_client.py` | AWS Bedrock invoke helpers (Voxtral ASR, Claude script-repair). |
| `config.py` | Run configuration and defaults. |
| `manifests.py` | Atomic file writes + run manifests. |
| `speakers.py` | Loads optional `speakers.yaml` label→name maps (project + per-output override). |
| `spell_corrections.py` | Loads optional `spell_corrections.yaml` domain spelling fixes. |
| `corrections.py` | Context-correction helpers applied before humanize. |
| `coalesce.py` | Merges adjacent same-speaker turns. |
| `timestamps.py` | Timestamp/`HH:MM:SS` helpers. |
| `run_report.py` | Builds the run-summary payload. |
| `loop_guard.py` | Guards against runaway retries in chunk processing. |
| `applescript.py` | Optional macOS desktop notification on completion. |
| `stages/prepare.py` | Normalise media to 16 kHz mono WAV via ffmpeg. |
| `stages/chunking.py` | Split a WAV into fixed-length windows. |
| `stages/diarize.py` | Run pyannote diarization → speaker turns JSON. |
| `stages/humanize.py` | Voxtral ASR + Claude script-repair → speaker-labelled Markdown. |
| `stages/translate.py` | Faithful English translation of the transcript. |
| `stages/report.py` | Emit the run summary. |

## Data flow

```
prepare   : source media           → audio.wav (16 kHz mono)
chunk     : audio.wav              → chunks/NNN.wav  (fixed windows)
diarize   : audio.wav              → turns.json      (speaker, start, end)
humanize  : chunks + turns.json    → transcript.md   (speaker-labelled paragraphs)
translate : transcript.md          → transcript.en.md (optional)
report    : run state              → stdout summary  (+ optional notification)
```

The `humanize`, `translate`, and `report` stages are importable from
`audio_transcription_pipeline.stages` so they can be chained into a custom orchestrator
around the diarized turns.

## External dependencies

- **ffmpeg** — media normalisation (must be on `PATH`).
- **AWS Bedrock** — Voxtral (ASR) + Claude (script-repair / translation). Credentials via the
  standard AWS chain or `AWS_BEARER_TOKEN_BEDROCK`.
- **pyannote.audio** + **torch** (optional `diarization` extra) — local speaker diarization;
  the model is fetched from HuggingFace using `HF_TOKEN`.
