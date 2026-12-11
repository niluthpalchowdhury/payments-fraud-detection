#!/usr/bin/env bash
# Rebuilds everything: simulated data -> SQLite -> features -> the three notebooks (executed in place).
# On macOS XGBoost needs OpenMP:  brew install libomp
set -euo pipefail
cd "$(dirname "$0")"

[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
export PATH="$PWD/.venv/bin:$PATH"

python src/generate_data.py
python -m src.load_sqlite
python -m src.features
cd notebooks
for n in 01_analytics_and_eda 02_features_and_modeling 03_decisioning_and_monitoring; do
  echo "running $n"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$n.ipynb"
done
