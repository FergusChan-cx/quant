#!/bin/bash
set -euo pipefail
cd /mnt/storage/chenxi/quant/baseline_review_20261129
mkdir -p data/us/pit_external
cd data/us/pit_external
cd "$(pwd -P)"
api=https://api.github.com/repos/Johnbrick123/sp500-data
release=https://github.com/Johnbrick123/sp500-data/releases/download/data
branch=https://raw.githubusercontent.com/Johnbrick123/sp500-data/main
curl --fail --silent --show-error --location --retry 1 --max-time 45 "$api/releases/tags/data" -o release.json
/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python -B -c 'import json; d=json.load(open("release.json")); print({k:d.get(k) for k in ("id","published_at","updated_at","tag_name")}); print([(a["name"],a["size"],a.get("digest")) for a in d["assets"]])'
for name in prices.parquet membership_intervals.parquet; do
  if ! curl --fail --silent --show-error --location --retry 2 --max-time 200 "$release/$name" -o "$name.part"; then
    curl --fail --silent --show-error --location --retry 1 --max-time 100 "$branch/data/$name" -o "$name.part"
  fi
  mv "$name.part" "$name"
done
for name in no_trade_days.csv exit_gaps.csv renames.csv; do
  curl --fail --silent --show-error --location --retry 1 --max-time 30 "$branch/data/$name" -o "$name" || true
done
sha256sum -- prices.parquet membership_intervals.parquet
/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python -B -c 'import pyarrow.parquet as p; print([(n,p.ParquetFile(n).metadata.num_rows,str(p.read_schema(n))) for n in ("prices.parquet","membership_intervals.parquet")])'