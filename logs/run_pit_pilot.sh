#!/bin/bash
set -euo pipefail
cd /mnt/storage/chenxi/quant/baseline_review_20261129
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MLFLOW_ALLOW_FILE_STORE=true PYTHONDONTWRITEBYTECODE=1
PY=/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python
"$PY" -B logs/prep_external_quotes.py
for arm in sp500pit_external sp500current_external; do
  US_MLRUNS="$PWD/results/us/_mlruns_$arm" "$PY" -B logs/run_external_us.py "$arm" 0
done