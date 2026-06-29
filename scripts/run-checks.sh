#!/usr/bin/env bash
# run-checks.sh — the full local quality gate: lint + format check + tests.
# Mirrors CI (.github/workflows/ci.yml). Exits non-zero on the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."

# Prefer an activated venv; fall back to the repo .venv if present.
if [[ -z "${VIRTUAL_ENV:-}" && -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

echo "==> ruff lint"
ruff check .

echo "==> ruff format check"
ruff format --check .

echo "==> pytest"
pytest -q

echo
echo "All checks passed."
