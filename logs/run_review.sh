#!/bin/bash
set -euo pipefail
cd /mnt/storage/chenxi/quant/baseline_review_20261129
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MLFLOW_ALLOW_FILE_STORE=true PYTHONDONTWRITEBYTECODE=1
market="$1"
round="$2"
seeds="$3"
log="logs/${market}_${round}.log"
exec > "$log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "logs/${market}_${round}.exit"; exit "$code"' EXIT
date -u
/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python -B "src/${market}_run.py" --stage full --seeds "$seeds"
date -u
