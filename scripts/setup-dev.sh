#!/usr/bin/env bash
# setup-dev.sh — create a virtualenv, install the package + dev tools, wire pre-commit.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.11}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "error: $PY not found. Install Python 3.11+ or set PYTHON=<interpreter>." >&2
  exit 1
fi

echo "==> creating .venv with $PY"
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> upgrading pip"
python -m pip install --quiet --upgrade pip

echo "==> installing package + dev extras"
python -m pip install -e ".[dev]"

if command -v pre-commit >/dev/null 2>&1 || python -m pre_commit --version >/dev/null 2>&1; then
  echo "==> installing pre-commit hooks"
  pre-commit install || python -m pre_commit install || true
fi

echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Run all checks with:  ./scripts/run-checks.sh   (or: make check)"
