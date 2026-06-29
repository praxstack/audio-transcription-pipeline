# audio-transcription-pipeline

Turn a raw audio or video recording into a clean, speaker-labelled, optionally-translated
Markdown transcript.

The pipeline is a sequence of small, independently-runnable stages. It pairs **local
speaker diarization** (pyannote) with **AWS Bedrock** for the heavy lifting — Voxtral for
ASR and Claude for script-repair — so the slow, accuracy-critical steps run on managed
models while diarization stays on your machine.

It makes no assumption about the subject of the audio: meetings, interviews, lectures,
podcasts, and multi-speaker conversations all work the same way.

```
 source.(mp4|m4a|wav|…)
        │
        ▼
 ┌──────────────┐   ffmpeg                16 kHz mono WAV
 │   prepare    │ ───────────────────────────────────────────►
 └──────────────┘
        │
        ▼
 ┌──────────────┐   fixed-length windows for parallel ASR
 │    chunk     │ ───────────────────────────────────────────►
 └──────────────┘
        │
        ▼
 ┌──────────────┐   pyannote (local)      speaker-labelled turns (JSON)
 │   diarize    │ ───────────────────────────────────────────►
 └──────────────┘
        │
        ▼
 ┌──────────────┐   Bedrock: Voxtral ASR + Claude script-fix
 │   humanize   │   → clean, speaker-labelled Markdown paragraphs
 └──────────────┘
        │
        ▼
 ┌──────────────┐   Bedrock: faithful English translation (optional)
 │  translate   │ ───────────────────────────────────────────►
 └──────────────┘
```

## Why it exists

Off-the-shelf ASR gives you a wall of unattributed, error-riddled text. This pipeline
adds the parts that make a transcript actually usable:

- **Speaker attribution** — pyannote diarization runs locally, so who-said-what is
  resolved without shipping audio to a third-party diarization API.
- **Script repair, not just ASR** — a second Claude pass fixes mis-recognised words,
  split/merged tokens, and homophone errors using surrounding context, while preserving
  every substantive statement (no summarising, no dropped turns).
- **Code-switch aware translation** — an optional faithful-translation stage renders
  mixed-language speech into English while keeping proper nouns and technical terms verbatim.
- **Deterministic, resumable stages** — each stage reads/writes files and can be re-run in
  isolation, so a failure half-way through doesn't cost you the whole run.

## Install

```bash
pip install -e .
# diarization extras (pyannote + torch) are heavy; install only if you need the diarize stage:
pip install -e ".[diarization]"
```

Requires Python 3.11+ and `ffmpeg` on your `PATH`.

## AWS Bedrock access

The `humanize` and `translate` stages call AWS Bedrock. Provide credentials the usual way
(`AWS_BEARER_TOKEN_BEDROCK`, an `AWS_PROFILE`, or the standard credential chain) and set
your region. No keys are stored in this repo.

## Usage

```bash
# 1. normalise media to 16 kHz mono WAV
atp prepare recording.mp4 out/audio.wav

# 2. split into 60-second windows
atp chunk out/audio.wav out/chunks --seconds 60

# 3. diarize speakers locally (needs a HuggingFace token for the pyannote model)
atp diarize out/audio.wav out/turns.json --hf-token "$HF_TOKEN"
```

The `humanize`, `translate`, and `report` stages are importable from
`audio_transcription_pipeline.stages` and are designed to be chained into your own
orchestration around the diarized turns.

## Configuration

- `speakers.yaml` — optional per-run map of diarization labels (`SPEAKER_00`) to display
  names, with a project-level default and a per-output override.
- `spell_corrections.yaml` — optional domain spelling fixes applied during `humanize`
  (per-key override semantics).

## Layout

```
src/audio_transcription_pipeline/
  cli.py            command-line entry point
  prompts.py        generic ASR / humanize / translate prompts
  bedrock_client.py Bedrock invoke helpers (Voxtral + Claude)
  config.py         run configuration
  manifests.py      atomic file writes + run manifests
  speakers.py       speaker-label config loader
  spell_corrections.py
  stages/
    prepare.py  chunking.py  diarize.py  humanize.py  translate.py  report.py
```

## License

MIT — see [LICENSE](./LICENSE).
