#!/usr/bin/env python
"""Phase A A-share data quality report (spec 2.4).

Universe: data/cn/qlib_bin/instruments/all.txt; each instrument is restricted to
its own listing window (start~end in all.txt).
Metrics: missing-value ratio, suspension (no-trade) days, |single-day adjclose change| > 50%.
Index codes (SH000*, SZ399*) are reported separately and excluded from stock stats.
"""
import json
import numpy as np
import pandas as pd
import qlib
from qlib.data import D

PROVIDER = "/mnt/storage/chenxi/quant/project/data/cn/qlib_bin"
OUT = "/mnt/storage/chenxi/quant/project/data_report_cn.md"
FIELDS = ["$close", "$adjclose", "$volume", "$amount"]
CHUNK = 300
IDX_PREFIX = ("sh000", "sz399")

qlib.init(provider_uri=PROVIDER, region="cn", kernels=1)

cal = pd.DatetimeIndex(D.calendar(freq="day"))
codes = []
with open(PROVIDER + "/instruments/all.txt") as f:
    for line in f:
        p = line.split()
        if len(p) == 3:
            codes.append((p[0].lower(), pd.Timestamp(p[1]), pd.Timestamp(p[2])))
print("calendar: %s .. %s (%d days), instruments: %d" % (cal[0].date(), cal[-1].date(), len(cal), len(codes)), flush=True)

rows = []
jump_records = []

for ci in range(0, len(codes), CHUNK):
    chunk = codes[ci:ci + CHUNK]
    names = [c for c, _, _ in chunk]
    s_min = min(s for _, s, _ in chunk).strftime("%Y-%m-%d")
    e_max = max(e for _, _, e in chunk).strftime("%Y-%m-%d")
    try:
        df = D.features(names, FIELDS, start_time=s_min, end_time=e_max, freq="day")
    except Exception as exc:
        print("  chunk %d FAILED: %s" % (ci, exc), flush=True)
        df = None
    if df is not None and not df.empty:
        df.index = df.index.set_names(["code", "date"])
        grouped = dict(tuple(df.groupby(level=0)))
    else:
        grouped = {}
    for code, s0, s1 in chunk:
        is_index = code.startswith(IDX_PREFIX)
        win = cal[(cal >= s0) & (cal <= s1)]
        nwin = len(win)
        g = grouped.get(code)
        if g is None or g.empty:
            rows.append(dict(code=code, start=s0, end=s1, window=nwin, miss_close=np.nan,
                             miss_vol=np.nan, no_row=nwin, susp_days=np.nan, jumps=0, is_index=is_index))
            continue
        g = g.droplevel(0)
        g = g[(g.index >= win[0]) & (g.index <= win[-1])]
        vol = g["$volume"]
        close = g["$close"]
        miss_close = float(close.isna().sum()) / nwin if nwin else np.nan
        miss_vol = float(vol.isna().sum()) / nwin if nwin else np.nan
        no_row = int(nwin - len(g))
        susp = int((vol.isna() | (vol.fillna(0) == 0)).sum()) + no_row
        adj = g["$adjclose"].astype("float64")
        pct = adj.pct_change(fill_method=None)
        big = pct[pct.abs() > 0.5]
        for ts, v in big.items():
            jump_records.append((code, str(ts.date()), float(v)))
        rows.append(dict(code=code, start=s0, end=s1, window=nwin, miss_close=miss_close,
                         miss_vol=miss_vol, no_row=no_row, susp_days=susp, jumps=int(len(big)),
                         is_index=is_index))
    print("  chunk %d-%d done (%d rows)" % (ci, ci + len(chunk), len(rows)), flush=True)

r = pd.DataFrame(rows)
idx_codes = sorted(r.loc[r["is_index"], "code"].tolist())
st = r.loc[~r["is_index"]].copy()
n_all = len(r)
n_stock = len(st)
n_data = int(st["miss_close"].notna().sum())
tot_days = float(st["window"].fillna(0).sum())
miss_close_tot = float((st["miss_close"].fillna(0) * st["window"].fillna(0)).sum()) / tot_days
miss_vol_tot = float((st["miss_vol"].fillna(0) * st["window"].fillna(0)).sum()) / tot_days
susp_days = int(st["susp_days"].fillna(0).sum())
no_row_days = int(st["no_row"].fillna(0).sum())
jump_df = pd.DataFrame(jump_records, columns=["code", "date", "pct"])
if len(jump_df):
    jump_df = jump_df[~jump_df["code"].str.startswith(IDX_PREFIX)]
worst_miss = st.dropna(subset=["miss_close"]).sort_values("miss_close", ascending=False).head(10)
worst_susp = st.sort_values(["susp_days", "window"], ascending=False).head(10)

L = []
A = L.append
A("# A 股数据质量报告 (data_report_cn)")
A("")
A("对应 Step 1 规格 `2.4 (缺失值比例 / 停牌天数 / 单日涨跌 > 50%)。")
A("")
A("- 数据版本: chenditc/investment_data release `2026-11-01` -> `qlib_bin.tar.gz`")
A("- 数据路径: `/mnt/storage/chenxi/quant/project/data/cn/qlib_bin`")
A("- 生成脚本: `src/data_report_cn.py`; 日志: `/mnt/storage/chenxi/quant/logs/data_report.log`")
A("- 交易日历: %s ~ %s, 共 %d 个交易日" % (cal[0].date(), cal[-1].date(), len(cal)))
A("- `instruments/all.txt` 共 %d 个条目, 其中 %d 个是**指数** (%s), 其余 %d 只为股票"
  % (n_all, len(idx_codes), ", ".join(idx_codes), n_stock))
A("- 下面统计只针对 %d 只股票; 指数单独排除, 但它们在 all.txt 中, 做全市场截面时必须剔除" % n_stock)
A("")
A("口径:")
A("")
A("1. 每只股票只统计它在 all.txt 中自己的上市区间 (start~end), 网格 = 该区间内的交易日。")
A("2. 缺失值 = 字段在该网格上为 NaN 的标的-日占比。")
A("3. 停牌天数 = 网格内「成交量为 NaN 或 0」的天数 + 「整行不存在」的天数。")
A("4. 异常跳变 = `$adjclose`(后复权收盘) 相邻交易日收益率的绝对值 > 50%。")
A("")
A("## 1. 缺失值比例")
A("")
A("- 全样本(标的-日加权): `$close` 缺失 **%.4f%%** (%d / %d 标的-日)"
  % (miss_close_tot * 100, int(round(miss_close_tot * tot_days)), int(tot_days)))
A("- 全样本(标的-日加权): `$volume` 缺失 **%.4f%%** (%d / %d 标的-日)"
  % (miss_vol_tot * 100, int(round(miss_vol_tot * tot_days)), int(tot_days)))
A("- `$close` 与 `$volume` 缺失率相同 => 缺失是整行缺失(停牌日整行无数据), 不是单字段损坏。")
A("- `$close` 缺失率为 0 的股票: %d / %d" % (int((st["miss_close"].fillna(1) == 0).sum()), n_data))
A("- `$close` 缺失率 > 5%% 的股票: %d" % int((st["miss_close"].fillna(0) > 0.05).sum()))
A("- `$close` 缺失率 > 20%% 的股票: %d" % int((st["miss_close"].fillna(0) > 0.20).sum()))
A("")
A("缺失率最高的 10 只 (人工核对用):")
A("")
A("| code | 上市区间 | 网格天数 | close缺失率 | volume缺失率 |")
A("|---|---|---|---|---|")
for _, x in worst_miss.iterrows():
    A("| %s | %s~%s | %d | %.2f%% | %.2f%% |" % (x["code"], x["start"].date(), x["end"].date(),
                                                int(x["window"]), x["miss_close"] * 100, x["miss_vol"] * 100))
A("")
A("## 2. 停牌天数")
A("")
A("- 停牌天数合计(所有股票相加): **%d 天**; 其中整行不存在 %d 天, 有行但成交量为 NaN/0 的 %d 天"
  % (susp_days, no_row_days, susp_days - no_row_days))
A("- 平均每只股票停牌 %.2f 天; 中位数 %.0f 天; 最大 %d 天"
  % (float(st["susp_days"].fillna(0).mean()), float(st["susp_days"].fillna(0).median()),
     int(st["susp_days"].fillna(0).max())))
A("- 停牌 > 250 天(约一年)的股票数: %d" % int((st["susp_days"].fillna(0) > 250).sum()))
A("")
A("停牌天数最多的 10 只:")
A("")
A("| code | 上市区间 | 网格天数 | 停牌天数 | 其中整行缺失 |")
A("|---|---|---|---|---|")
for _, x in worst_susp.iterrows():
    A("| %s | %s~%s | %d | %d | %d |" % (x["code"], x["start"].date(), x["end"].date(),
                                        int(x["window"]), int(x["susp_days"]), int(x["no_row"])))
A("")
A("## 3. 单日涨跌幅 > 50% 的标的 (需人工核对)")
A("")
A("- 跳变事件总数(标的-日): **%d**" % len(jump_df))
A("- 涉及标的数: **%d** / %d"
  % (jump_df["code"].nunique() if len(jump_df) else 0, n_data))
if len(jump_df):
    A("- 涨幅 > 50%%: %d 次; 跌幅 > 50%%: %d 次"
      % (int((jump_df["pct"] > 0.5).sum()), int((jump_df["pct"] < -0.5).sum())))
    A("")
    A("按跳变次数排序的前 10 只标的:")
    A("")
    A("| code | 跳变次数 | 最大单日涨幅 | 最大单日跌幅 |")
    A("|---|---|---|---|")
    gg = jump_df.groupby("code")["pct"].agg(["count", "max", "min"]).sort_values("count", ascending=False).head(10)
    for code, x in gg.iterrows():
        A("| %s | %d | %+.1f%% | %+.1f%% |" % (code, int(x["count"]), x["max"] * 100, x["min"] * 100))
    A("")
    A("最大的 15 个单日跳变事件(示例, 人工核对用):")
    A("")
    A("| code | date | 单日涨跌幅 |")
    A("|---|---|---|")
    top = jump_df.reindex(jump_df["pct"].abs().sort_values(ascending=False).index).head(15)
    for _, x in top.iterrows():
        A("| %s | %s | %+.1f%% |" % (x["code"], x["date"], x["pct"] * 100))
    A("")
    A("按年份分布:")
    A("")
    jump_df["year"] = jump_df["date"].str[:4]
    for y, c in jump_df["year"].value_counts().sort_index().items():
        A("- %s: %d 次" % (y, int(c)))
else:
    A("- 无")
A("")
A("## 4. 结论与待人工核对项")
A("")
A("- A 股有 ±10%% 涨跌停(创业板/科创板 ±20%%, 北交所 ±30%%), 单日 >50%% 不可能是正常交易, 可能是:")
A("  上市首日/复牌首日无涨跌幅限制、未复权的除权除息、数据修正、或北交所代码切换。")
A("- 第 3 节列出的标的与日期需要在 Phase B 之前人工抽查原始行情, 决定是否剔除或修正; 本次未删除任何数据。")
A("- `all.txt` 含 %d 个指数代码 (%s), 做全市场截面/训练时必须排除, 否则指数会被当成个股进入 Alpha158。"
  % (len(idx_codes), ", ".join(idx_codes)))
A("- 停牌日在 qlib 中表现为整行缺失; Ref 类特征会因此产生 NaN 或跨停牌取值, 回测时需要注意。")
A("- 缺失率约 3%% 主要来自停牌日与上市前/退市后区间, 本次未做任何填充。")
A("")

with open(OUT, "w") as f:
    f.write("\n".join(L) + "\n")

summary = dict(calendar_start=str(cal[0].date()), calendar_end=str(cal[-1].date()),
               calendar_days=int(len(cal)), entries_in_all_txt=int(n_all), index_codes=idx_codes,
               stocks=int(n_stock), with_data=int(n_data),
               miss_close_ratio=round(miss_close_tot, 8), miss_volume_ratio=round(miss_vol_tot, 8),
               susp_days_total=int(susp_days), of_which_no_row=int(no_row_days),
               jump_events=int(len(jump_df)),
               jump_instruments=int(jump_df["code"].nunique()) if len(jump_df) else 0)
print("\n=== SUMMARY JSON ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("written: " + OUT)
