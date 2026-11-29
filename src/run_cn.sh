#!/usr/bin/env bash
# One command for the A-share baseline.
#   bash src/run_cn.sh --stage smoke
#   bash src/run_cn.sh --stage full
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# mlflow>=3 refuses its file backend by default; qlib's recorder (LGBModel.fit logging,
# qrun for the official repro) needs it. Tracking dir stays inside the project: ./mlruns
export MLFLOW_ALLOW_FILE_STORE=true
PY="${PY:-/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python}"
exec "$PY" -m cn_run "$@"
