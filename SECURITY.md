# Security Policy

## Supported versions

This project is pre-1.0; security fixes are applied to the latest `main`.

## Reporting a vulnerability

Please report security issues privately rather than opening a public issue.

- Open a **GitHub Security Advisory** on this repository
  (`Security` tab → `Report a vulnerability`), or
- Contact the maintainer through the address listed on the GitHub profile
  [`@praxstack`](https://github.com/praxstack).

Please include a description, reproduction steps, and impact assessment. You will get an
acknowledgement, and a fix or mitigation timeline once the report is triaged.

## Handling credentials

This tool calls **AWS Bedrock** and (optionally) downloads a **pyannote** model from
HuggingFace. It reads those credentials from the environment at runtime and **never stores,
logs, or commits them**:

- `AWS_BEARER_TOKEN_BEDROCK`, `AWS_PROFILE`, or the standard AWS credential chain.
- `HF_TOKEN` (passed explicitly to the `diarize` stage).

Rules for contributors and users:

- **Never** commit `.env`, key files, real tokens, or real audio/transcripts.
- The repository ships **no** credentials. If you ever find one in history, treat it as
  compromised, rotate it immediately, and report it.
- `.gitignore` excludes media files (`*.wav`, `*.mp4`, `*.m4a`) and local virtualenvs by
  default — keep it that way.

## Data privacy

Audio is processed locally for diarization (pyannote) and sent to AWS Bedrock for ASR and
script-repair. No audio or transcript content is persisted by this project outside the output
paths you specify. You are responsible for the privacy of the recordings you process and for
your AWS data-handling configuration.
