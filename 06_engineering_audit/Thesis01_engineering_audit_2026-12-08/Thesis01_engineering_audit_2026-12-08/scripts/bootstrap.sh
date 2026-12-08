#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -m venv "$ROOT/.venv"
if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
else
  # Windows-style virtual environment is not expected in this Bash script.
  echo "Virtual environment activation script not found." >&2
  exit 2
fi
python -m pip install --upgrade pip
python -m pip install -r "$ROOT/requirements.txt"
cd "$ROOT"
PYTHONPATH=src python -m pytest -q tests
python scripts/verify_bundle.py
