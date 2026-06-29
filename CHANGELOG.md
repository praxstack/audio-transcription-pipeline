# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Project documentation: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`.
- `docs/` — `ARCHITECTURE.md`, `CONFIGURATION.md`, `USAGE.md`.
- `scripts/` — `setup-dev.sh`, `run-checks.sh`, `transcribe-sample.sh`.
- `.github/` — CI workflow (lint + test on push/PR), issue templates, and a pull-request template.
- `.pre-commit-config.yaml` and a `Makefile` with `install`, `test`, `lint`, `fmt`, `check`, `clean`.
- README badges and table of contents.
- `ruff` added to the `dev` optional-dependency group for linting and formatting.

## [0.1.0]

### Added
- Initial public release of the domain-neutral audio transcription pipeline.
- Stages: `prepare`, `chunk`, `diarize`, `humanize`, `translate`, `report`.
- `atp` CLI exposing `prepare`, `chunk`, and `diarize` subcommands.
- Local speaker diarization (pyannote) + AWS Bedrock (Voxtral ASR + Claude script-repair).
- Unit test suite (63 tests).
