#!/bin/bash
set -euo pipefail
cd /mnt/storage/chenxi/quant/baseline_review_20261129
arm="$1"
suffix="$2"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MLFLOW_ALLOW_FILE_STORE=true PYTHONDONTWRITEBYTECODE=1 US_MLRUNS="$PWD/results/us/_mlruns_$arm"
exec > "logs/${arm}_${suffix}.log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "logs/${arm}_${suffix}.exit"; exit "$code"' EXIT
/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python -B logs/run_external_us.py "$arm" 1,2,3,4