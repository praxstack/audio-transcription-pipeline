# Contributing

Thanks for your interest in improving **audio-transcription-pipeline**. This document
covers how to set up a development environment, the quality bar a change must clear, and
how to propose it.

## Ground rules

- Be respectful — see [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md).
- This is a **domain-neutral** transcription tool. Keep it that way: do not add features,
  prompts, or examples that assume a specific sensitive domain (medical, legal, etc.).
- Never commit secrets, credentials, real audio, or personal data. See [SECURITY.md](./SECURITY.md).

## Development setup

Requires **Python 3.11+** and **ffmpeg** on your `PATH`.

```bash
git clone https://github.com/praxstack/audio-transcription-pipeline.git
cd audio-transcription-pipeline
./scripts/setup-dev.sh        # creates .venv, installs the package + dev tools, wires pre-commit
```

Or manually:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

The heavy `diarization` extra (pyannote + torch) is optional and only needed to exercise the
`diarize` stage:

```bash
pip install -e ".[dev,diarization]"
```

## The quality bar

Every change must pass the full local check suite before review:

```bash
make check          # == ruff lint + format check + pytest
# or
./scripts/run-checks.sh
```

Specifically:

- `ruff check .` — lint clean (no new warnings).
- `ruff format --check .` — formatting matches.
- `pytest` — **all tests pass**. Never weaken or skip a test to make it green.
- New behavior ships with a test. Bug fixes ship with a regression test.

CI runs the same checks on every push and pull request (see `.github/workflows/ci.yml`).

## Project layout

```
src/audio_transcription_pipeline/
  cli.py              command-line entry point (prepare / chunk / diarize)
  prompts.py          generic ASR / humanize / translate prompt templates
  bedrock_client.py   AWS Bedrock invoke helpers (Voxtral + Claude)
  config.py           run configuration
  manifests.py        atomic file writes + run manifests
  speakers.py         speaker-label config loader
  spell_corrections.py
  stages/             prepare · chunking · diarize · humanize · translate · report
tests/unit/           one test module per source module
docs/                 ARCHITECTURE · CONFIGURATION · USAGE
scripts/              setup-dev · run-checks · transcribe-sample
```

See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for how the stages fit together.

## Commit & PR conventions

- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`,
  `refactor:`, `test:`, `chore:`, `ci:`.
- Keep each PR focused on one logical change.
- Fill in the PR template; link any related issue.
- Update `CHANGELOG.md` under `## [Unreleased]` for user-visible changes.

## Reporting bugs / requesting features

Open an issue using the templates under `.github/ISSUE_TEMPLATE/`. Include your OS, Python
version, ffmpeg version, and a minimal reproduction where possible.
