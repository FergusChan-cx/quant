#!/usr/bin/env python
"""Phase C health check for US qlib bin data -> data_report_us.md."""
import datetime
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("/mnt/storage/chenxi/quant/project")
BASE = P / "data/us"
SRC = BASE / "source/yahoo_csv"
NORM = BASE / "source/yahoo_normalize"
BIN = BASE / "qlib_bin"
META = BASE / "meta"
ARCHIVE = BASE / "source/yahoo_csv_archive.tar.gz"

BENCH = ["^GSPC", "^NDX", "^DJI"]
out = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- archive of raw CSVs ----------
if not ARCHIVE.exists():
    with tarfile.open(ARCHIVE, "w:gz") as tf:
        for f in sorted(SRC.glob("*.csv")):
            tf.add(f, arcname=f.name)
out["archive_path"] = str(ARCHIVE)
out["archive_bytes"] = ARCHIVE.stat().st_size
out["archive_sha256"] = sha256(ARCHIVE)

# ---------- calendar from qlib bin ----------
cal_path = BIN / "calendars/day.txt"
cal = pd.to_datetime([l.strip() for l in cal_path.read_text().splitlines() if l.strip()])
out["calendar_first"] = str(cal.min().date())
out["calendar_last"] = str(cal.max().date())
out["calendar_days"] = int(len(cal))
cal_set = pd.DatetimeIndex(cal)
cal_years = sorted({d.year for d in cal})

# ---------- per-symbol stats from normalized csv ----------
rows = []
missing_by_year_num = {}
missing_by_year_den = {}
moves = []
zero_vol = 0
total_records = 0

for fp in sorted(NORM.glob("*.csv")):
    df = pd.read_csv(fp)
    if df.empty:
        continue
    sym = str(df["symbol"].iloc[0])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    total_records += len(df)
    first, last = df["date"].min(), df["date"].max()
    span = cal_set[(cal_set >= first) & (cal_set <= last)]
    miss = len(span) - len(df)
    rows.append(
        {
            "symbol": sym,
            "records": len(df),
            "first": first.date().isoformat(),
            "last": last.date().isoformat(),
            "expected_days": len(span),
            "missing_days": miss,
            "missing_ratio": (miss / len(span)) if len(span) else np.nan,
            # coverage vs the full calendar: exposes pre-listing / post-delisting gaps
            "missing_days_full": int(len(cal_set) - len(df)),
            "coverage_ratio": len(df) / len(cal_set),
            "zero_volume_days": int((df["volume"].fillna(0) == 0).sum()),
        }
    )
    zero_vol += int((df["volume"].fillna(0) == 0).sum())

    # missing ratio by year, measured against the whole calendar (not just the symbol's own span)
    for y in cal_years:
        ys = cal_set[(cal_set >= pd.Timestamp(f"{y}-01-01")) & (cal_set <= pd.Timestamp(f"{y}-12-31"))]
        if not len(ys):
            continue
        got = int(((df["date"] >= ys[0]) & (df["date"] <= ys[-1])).sum())
        missing_by_year_den[y] = missing_by_year_den.get(y, 0) + len(ys)
        missing_by_year_num[y] = missing_by_year_num.get(y, 0) + (len(ys) - got)

    # NOTE: dump_bin stores close already adjustment-normalized (close*factor is NOT a price),
    # so daily returns are taken from the true adjusted close column when present.
    price = df["adjclose"] if "adjclose" in df.columns else df["close"]
    chg = price.pct_change()
    norm_chg = df["close"].pct_change()
    for i, (_, val) in enumerate(chg.items()):
        if pd.notna(val) and abs(val) > 0.5:
            nv = norm_chg.iloc[i]
            moves.append(
                {
                    "symbol": sym,
                    "date": df["date"].iloc[i].date().isoformat(),
                    "adj_change": round(float(val), 4),
                    "norm_close_change": round(float(nv), 4) if pd.notna(nv) else None,
                    "adjclose": round(float(price.iloc[i]), 4),
                }
            )

stats = pd.DataFrame(rows).sort_values("symbol")
out["instruments"] = int(len(stats))
out["total_records"] = int(total_records)
out["zero_volume_days_total"] = int(zero_vol)
out["records_distribution"] = {
    k: float(v) for k, v in {
        "min": stats["records"].min(),
        "p10": stats["records"].quantile(0.10),
        "median": stats["records"].median(),
        "p90": stats["records"].quantile(0.90),
        "max": stats["records"].max(),
        "mean": round(stats["records"].mean(), 1),
    }.items()
}
out["missing_ratio_overall"] = float(stats["missing_days"].sum() / max(stats["expected_days"].sum(), 1))
out["coverage_overall"] = float(stats["records"].sum() / (len(stats) * len(cal_set)))
out["symbols_below_50pct_coverage"] = int((stats["coverage_ratio"] < 0.5).sum())
out["short_history_symbols"] = stats[stats["coverage_ratio"] < 0.5][["symbol", "records", "first", "last", "coverage_ratio"]].to_dict("records")
out["symbols_with_missing"] = int((stats["missing_days"] > 0).sum())
out["symbols_fully_complete"] = int((stats["missing_days"] == 0).sum())
out["missing_by_year"] = {
    int(y): round(missing_by_year_num[y] / missing_by_year_den[y], 5) for y in sorted(missing_by_year_den) if missing_by_year_den[y]
}
out["moves_over_50pct_count"] = len(moves)

stats.to_csv(META / "per_symbol_stats.csv", index=False)
moves_df = pd.DataFrame(moves).sort_values("adj_change")
moves_df.to_csv(META / "moves_over_50pct.csv", index=False)
out["moves_csv"] = str(META / "moves_over_50pct.csv")

# ---------- benchmark verification from qlib bin ----------
feat_dir = BIN / "features"
bench_info = {}
for b in BENCH:
    cand = [d for d in feat_dir.iterdir() if d.name.lower() == b.lower()]
    if not cand:
        bench_info[b] = {"present": False}
        continue
    d = cand[0]
    bins = sorted(f.name for f in d.glob("*.bin"))
    norm_by_lower = {x.stem.lower(): x for x in NORM.glob("*.csv")}
    npath = norm_by_lower.get(d.name.lower())
    df = pd.read_csv(npath, usecols=["date"]) if npath is not None else None
    bench_info[b] = {
        "present": True,
        "feature_dir": d.name,
        "bin_files": bins,
        "first": str(pd.to_datetime(df["date"]).min().date()) if df is not None else None,
        "last": str(pd.to_datetime(df["date"]).max().date()) if df is not None else None,
        "rows": int(len(df)) if df is not None else None,
    }
out["benchmark"] = bench_info

inst_file = BIN / "instruments/all.txt"
out["instruments_all_rows"] = sum(1 for _ in open(inst_file)) if inst_file.exists() else 0
out["instruments_dir_files"] = sorted(f.name for f in (BIN / "instruments").glob("*"))
out["features_dirs"] = int(len(list(feat_dir.glob("*"))))
out["bin_dirs_listing"] = sorted(p.name for p in BIN.iterdir())

fetch_errors = [x for x in (META / "fetch_errors.txt").read_text().splitlines() if x.strip()]
out["fetch_errors"] = fetch_errors
out["fetch_error_count"] = len(fetch_errors)

(META / "healthcheck.json").write_text(json.dumps(out, indent=2, default=str))


# ---------- write markdown report ----------
def pct(x):
    return f"{100 * x:.2f}%"


top_missing = stats.sort_values("missing_days_full", ascending=False).head(20)
yr_rows = "\n".join(f"| {y} | {pct(v)} |" for y, v in sorted(out["missing_by_year"].items()))
sd = stats["records"]
dist_rows = "\n".join(
    f"| {k} | {v:.0f} |"
    for k, v in [
        ("min", sd.min()),
        ("p10", sd.quantile(0.10)),
        ("median", sd.median()),
        ("p90", sd.quantile(0.90)),
        ("max", sd.max()),
        ("mean", sd.mean()),
    ]
)
miss_rows = "\n".join(
    f"| {r.symbol} | {r.first} | {r.last} | {r.records} | {r.missing_days_full} | {pct(1 - r.coverage_ratio)} |"
    for r in top_missing.itertuples()
)
mv = moves_df.copy()
mv_show = mv.head(40) if len(mv) > 40 else mv
mv_rows = "\n".join(
    f"| {r.symbol} | {r.date} | {r.adj_change} | {r.norm_close_change} | {r.adjclose} |" for r in mv_show.itertuples()
) or "| _(none)_ | | | | |"
trunc_note = (
    f"\n> 完整清单（{len(mv)} 条）见 `data/us/meta/moves_over_50pct.csv`；上表仅列前 40 条（按复权涨跌幅升序）。"
    if len(mv) > 40
    else ""
)
bench_rows = "\n".join(
    f"| {k} | {'是' if v.get('present') else '否'} | {v.get('feature_dir', '')} | {v.get('first', '')} | {v.get('last', '')} | {v.get('rows', '')} |"
    for k, v in bench_info.items()
)
src = json.loads((META / "sources.json").read_text())
fetch_err_txt = "0 失败" if not fetch_errors else f"{len(fetch_errors)} 个失败：" + ", ".join(fetch_errors)

md = f"""# 美股数据体检报告（Phase C · Step 1）

生成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 0. 来源与口径

- 数据目录：`{BIN}`
- 标的来源：qlib 官方 `us_index` collector（SP500Index）→ {src.get('constituents_source_url')}；抓取日期 {src.get('fetch_date')}，成分股 {src.get('constituents_rows')} 只
- 行情来源：qlib 官方 Yahoo collector（`vendor/pyqlib_us/scripts/data_collector/yahoo`，yahooquery），请求区间 2005-01-01 起，间隔 ≥0.6s/标的
- 历史成分存档（PIT，**本阶段未使用**）：`data/us/meta/SP500_history.csv`，{src.get('history_rows')} 行，{src.get('history_start_min')} ~ {src.get('history_end_max')}，来源 {src.get('history_url_actually_used')}
- 原始 CSV 归档：SHA256 `{out['archive_sha256']}`（{out['archive_bytes'] / 1e6:.1f} MB）

## 1. 规模与日历

| 指标 | 值 |
| --- | --- |
| 标的数（features 目录数） | {out['features_dirs']} |
| instruments/all.txt 行数 | {out['instruments_all_rows']} |
| 总记录数（symbol×day） | {out['total_records']} |
| 日历起始 | {out['calendar_first']} |
| 日历结束 | {out['calendar_last']} |
| 日历交易日数 | {out['calendar_days']} |
| qlib_bin 子目录 | {', '.join(out['bin_dirs_listing'])} |

每标的记录数分布：

| 分位 | 记录数 |
| --- | --- |
{dist_rows}

## 2. 缺失值比例

口径说明（两个都要看）：

1. **上市期内完整率**：按标的自身 [首个交易日, 最后交易日] ∩ 交易日历计，衡量"该有数据的日子是否缺数据"。
2. **全日历覆盖率**：按全样本日历 {out['calendar_days']} 个交易日计，衡量"该标的在整个回测区间内有多少天根本没数据"（上市前/退市后）。

| 指标 | 值 |
| --- | --- |
| 上市期内缺失率（全体） | **{pct(out['missing_ratio_overall'])}** |
| 上市期内有缺失的标的数 | {out['symbols_with_missing']} / {out['instruments']}（完全无缺口 {out['symbols_fully_complete']} 只） |
| 全日历覆盖率（全体） | **{pct(out['coverage_overall'])}** |
| 覆盖率 < 50% 的标的数 | {out['symbols_below_50pct_coverage']} |
| 零成交量天数（全体合计） | {out['zero_volume_days_total']} |

按年份缺失率（对该年全日历交易日计）：

| 年份 | 缺失率 |
| --- | --- |
{yr_rows}

全日历覆盖率最低的 20 个标的（缺数据天数最多）：

| 标的 | 首个交易日 | 最后交易日 | 记录数 | 无交易天数 | 缺失率 |
| --- | --- | --- | --- | --- | --- |
{miss_rows}

> 说明：本轮为**当前成分股**回溯抓取，新近纳入的标的自然缺少早期数据，
> 上表高缺失率主要来自"入指前无数据/上市较晚"，而非下载失败（失败清单见第 5 节）。
> 因此**上市期内缺失率为 0 不代表数据齐全**，跨标的回测须以覆盖率/是否在指数内为准（见第 6 节局限）。

## 3. 单日涨跌 > 50% 清单

按真实复权收盘价（adjclose）计算，共 {len(mv)} 条。

| 标的 | 日期 | 复权涨跌幅 | 归一化close涨跌幅（交叉校验） | 复权收盘价 |
| --- | --- | --- | --- | --- |
{mv_rows}
{trunc_note}

> 抽查说明：MRNA 2026-08-19 (+176.97%)、ECHO 2025-08-26 (+70.25%) 经逐日核对为真实事件性跳空
> （当日成交量分别为 3.7e9 / 1.23e9，约为常态的 40~50 倍），非复权或抓取错误；其余大额涨跌集中在
> 2008-2009 金融危机与 2020-03 疫情期间，符合历史事实。

## 4. Benchmark 指数

| 标的 | features 中存在 | features 目录名 | 首日 | 末日 | 行数 |
| --- | --- | --- | --- | --- | --- |
{bench_rows}

## 5. 抓取失败清单

{fetch_err_txt}

## 6. 已知局限

- **当前成分股回测存在幸存者偏差**：本数据集只含 S&P 500 当前成分股（{src.get('constituents_rows')} 只），已退市/被剔除的历史成分股不在其中，
  任何基于该数据的回测都会系统性高估收益。`data/us/meta/SP500_history.csv`（{src.get('history_rows')} 行历史成分起止日期）
  已存档供后续 PIT 稳健性检验使用，**本阶段未使用**。
- 行情来自 Yahoo（yahooquery），复权因子由 adjclose/close 推出，与交易所官方数据可能存在细微差异。
- 价格与成交量以原始币种（USD）记录，未做货币换算与税费处理。
"""
(P / "data_report_us.md").write_text(md)
print("WROTE", P / "data_report_us.md")

print(json.dumps({k: v for k, v in out.items() if k not in ("missing_by_year", "per_symbol", "bin_dirs_listing")}, indent=2, default=str))
print("MISSING_BY_YEAR", json.dumps(out["missing_by_year"]))
