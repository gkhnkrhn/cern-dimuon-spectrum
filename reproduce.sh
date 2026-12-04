#!/usr/bin/env bash
# Reproduce the whole analysis: virtualenv -> dependencies -> data -> analysis -> tests.
# Extra arguments are passed to run_analysis.py.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if [ ! -d .venv ]; then
  echo "== Creating virtual environment (.venv)"
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== Installing Python packages"
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "== Getting the data"
./scripts/download_data.sh

echo "== Running the analysis"
python run_analysis.py --readme README.md "$@"

echo "== Running the tests"
pytest -q
