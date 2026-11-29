#!/bin/bash
set -euo pipefail
cd /mnt/storage/chenxi/quant/baseline_review_20261129
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MLFLOW_ALLOW_FILE_STORE=true PYTHONDONTWRITEBYTECODE=1 US_MLRUNS="$PWD/results/us/_mlruns_sp500pit_settled"
seed="$1"
tag="${2:-sp500pit_settled}"
exec > "logs/${tag}_s${seed}.log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "logs/${tag}_s${seed}.exit"; exit "$code"' EXIT
/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python -B logs/rerun_pit_settlement.py "$seed" "$tag"