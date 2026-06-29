#!/usr/bin/env bash
# transcribe-sample.sh — end-to-end helper: prepare -> chunk -> diarize for one input.
#
# This is a starting point for your own orchestration, not a turnkey product. The
# humanize/translate stages call AWS Bedrock and are intentionally left for you to wire
# around the diarized turns (see docs/USAGE.md).
#
# Usage:  ./scripts/transcribe-sample.sh <input-media> [out-dir]
# Env:    HF_TOKEN must be set (HuggingFace token for the pyannote model).
set -euo pipefail
cd "$(dirname "$0")/.."

INPUT="${1:?usage: transcribe-sample.sh <input-media> [out-dir]}"
OUT="${2:-out}"
SECONDS_PER_CHUNK="${SECONDS_PER_CHUNK:-60}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "error: HF_TOKEN is not set (needed for the diarize stage)." >&2
  exit 1
fi
if [[ -z "${VIRTUAL_ENV:-}" && -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

mkdir -p "$OUT/chunks"

echo "==> [1/3] prepare"
atp prepare "$INPUT" "$OUT/audio.wav"

echo "==> [2/3] chunk (${SECONDS_PER_CHUNK}s windows)"
atp chunk "$OUT/audio.wav" "$OUT/chunks" --seconds "$SECONDS_PER_CHUNK"

echo "==> [3/3] diarize"
atp diarize "$OUT/audio.wav" "$OUT/turns.json" --hf-token "$HF_TOKEN" --cache-dir .cache

echo
echo "Prepared audio, chunks, and speaker turns are in: $OUT/"
echo "Next: drive the humanize/translate stages over $OUT/turns.json (see docs/USAGE.md)."
