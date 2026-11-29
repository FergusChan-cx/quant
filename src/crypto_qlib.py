#!/usr/bin/env python3
"""Step 1 Phase D - Qlib bin conversion, universe-aware instruments, sampling check, health report.

Stages
  dump         run vendor pyqlib_crypto/scripts/dump_bin.py over data/crypto/csv
  instruments  rewrite instruments/all.txt with per-symbol pool entry/exit dates
  verify       sample >=3 symbols x 5 trading days, qlib bin vs the original archive CSV
  report       write data_report_crypto.md
"""
from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/storage/chenxi/quant/project")
CRY = ROOT / "data" / "crypto"
META = CRY / "meta"
CSVD = CRY / "csv"
RAW = CRY / "raw"
QLIB = CRY / "qlib_bin"
DUMP = Path("/mnt/storage/chenxi/quant/vendor/pyqlib_crypto/scripts/dump_bin.py")
PYEXE = "/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/python"
FIELDS = ["open", "high", "low", "close", "volume", "quote_volume", "factor"]
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_base", "taker_buy_quote", "ignore"]


def calendar() -> pd.DatetimeIndex:
    txt = (QLIB / "calendars" / "day.txt").read_text().split()
    return pd.DatetimeIndex(pd.to_datetime(txt))


def stage_dump(args) -> None:
    csv_dir = Path(args.csv_dir) if args.csv_dir else CSVD
    if QLIB.exists() and not args.keep:
        subprocess.run(["rm", "-rf", str(QLIB)], check=True)
    QLIB.mkdir(parents=True, exist_ok=True)
    cmd = [PYEXE, str(DUMP), "dump_all",
           "--data_path", str(csv_dir), "--qlib_dir", str(QLIB),
           "--freq", "day", "--date_field_name", "date",
           "--include_fields", ",".join(FIELDS),
           "--max_workers", str(args.works)]
    print("[dump] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout or "")[-3000:], flush=True)
    if r.returncode != 0:
        print("STDERR:", (r.stderr or "")[-3000:], flush=True)
        raise SystemExit(f"dump_bin failed rc={r.returncode}")
    n_feat = len(list((QLIB / "features").glob("*")))
    print(f"[dump] DONE features_dirs={n_feat} cal_days={len(calendar())}", flush=True)


def stage_instruments(args) -> None:
    cal = calendar()
    uni = pd.read_csv(META / "universe_by_month.csv")
    pool = uni[uni["in_universe"] == 1]
    segrows = []
    for sym, g in pool.groupby("symbol"):
        months = sorted(g["month"].unique())
        segs, cur = [], [months[0]]
        for m in months[1:]:
            if pd.Period(m, "M").ordinal - pd.Period(cur[-1], "M").ordinal == 1:
                cur.append(m)
            else:
                segs.append(cur)
                cur = [m]
        segs.append(cur)
        for s in segs:
            ws = pd.Period(s[0], "M").start_time
            we = pd.Period(s[-1], "M").end_time.normalize()
            d0 = cal[cal >= ws].min()
            d1 = cal[cal <= we].max()
            if pd.isna(d0) or pd.isna(d1) or d0 > d1:
                continue
            segrows.append({"symbol": sym, "start": d0.date(), "end": d1.date(),
                            "n_months": len(s)})
    seg = pd.DataFrame(segrows).drop_duplicates().sort_values(["symbol", "start"])
    seg.to_csv(META / "universe_segments.csv", index=False)
    agg = (seg.groupby("symbol").agg(start=("start", "min"), end=("end", "max"))
             .reset_index().sort_values("symbol"))
    inst = QLIB / "instruments"
    inst.mkdir(parents=True, exist_ok=True)
    lines = [f"{r.symbol.upper()}\t{r.start}\t{r.end}" for r in agg.itertuples()]
    (inst / "all.txt").write_text("\n".join(lines) + "\n")
    print(f"[instruments] symbols={len(agg)} segments={len(seg)} -> {inst/'all.txt'}", flush=True)
    print(agg.head(3).to_string(), flush=True)


def read_zip_row(sym: str, date: pd.Timestamp) -> dict | None:
    ym = date.strftime("%Y-%m")
    p = RAW / "monthly" / sym / f"{sym}-1d-{ym}.zip"
    if not p.exists():
        return None
    with zipfile.ZipFile(p) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        with zf.open(names[0]) as fh:
            df = pd.read_csv(fh, header=None, names=KLINE_COLS)
    if isinstance(df.iloc[0]["open_time"], str):
        df = df.iloc[1:].reset_index(drop=True)
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    df = df[ot.notna()].copy()
    ot = ot[ot.notna()]
    secs = ot.where(ot < 1e14, ot / 1e6)
    secs = secs.where(secs < 1e11, secs / 1e3)
    df["date"] = pd.to_datetime(secs.round().astype("int64"), unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    hit = df[df["date"] == date]
    if hit.empty:
        return None
    return {k: float(hit.iloc[0][k]) for k in ["open", "high", "low", "close", "volume", "quote_volume"]}


def stage_verify(args) -> None:
    import qlib
    from qlib.data import D
    qlib.init(provider_uri=str(QLIB), region="cn", expression_cache=None,
              dataset_cache=None, logging_level="ERROR")
    uni = pd.read_csv(META / "universe_by_month.csv")
    pool = set(uni[uni["in_universe"] == 1]["symbol"])
    syms = [s for s in (args.symbols.split(",") if args.symbols
                        else ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT"])
            if s in pool and (CSVD / f"{s}.csv").exists()]
    if len(syms) < 3:
        raise SystemExit(f"need >=3 pool symbols with csv, got {syms}")
    rows = []
    for sym in syms:
        own = pd.read_csv(CSVD / f"{sym}.csv")
        own["date"] = pd.to_datetime(own["date"])
        n = len(own)
        idx = sorted({int(round(q * (n - 1))) for q in (0.02, 0.25, 0.5, 0.75, 0.98)})
        dates = [own["date"].iloc[i] for i in idx]
        df = D.features([sym], ["$close", "$volume"],
                        start_time=dates[0], end_time=dates[-1])
        df.index.names = ["instrument", "datetime"]
        for d in dates:
            raw = read_zip_row(sym, d)
            if raw is None:
                rows.append({"symbol": sym, "date": d.date(), "status": "no raw row"})
                continue
            try:
                q = df.loc[(sym, d)]
                qc, qv = float(q["$close"]), float(q["$volume"])
            except KeyError:
                rows.append({"symbol": sym, "date": d.date(), "status": "no qlib row"})
                continue
            if pd.isna(qc) or pd.isna(qv):
                rows.append({"symbol": sym, "date": d.date(), "status": "qlib NaN"})
                continue
            rows.append({"symbol": sym, "date": d.date(),
                         "csv_close": raw["close"], "qlib_close": qc,
                         "d_close": qc - raw["close"],
                         "csv_volume": raw["volume"], "qlib_volume": qv,
                         "d_volume": qv - raw["volume"], "status": "ok"})
    res = pd.DataFrame(rows)
    out = META / "verify_sample.csv"
    res.to_csv(out, index=False, float_format="%.10g")
    pd.set_option("display.width", 250)
    print(res.to_string(index=False), flush=True)
    ok = res[res["status"] == "ok"]
    print(f"[verify] rows={len(res)} ok={len(ok)} symbols={res['symbol'].nunique()} "
          f"max_abs_d_close={ok['d_close'].abs().max():.3e} "
          f"max_abs_d_volume={ok['d_volume'].abs().max():.3e} -> {out}", flush=True)


def stage_arms(args) -> None:
    """instruments/crypto_pool_<arm>.txt: every symbol that ever entered that arm's monthly
    pool, with the [first pool month's first session, last pool month's last session] range.
    The monthly granularity itself is applied to the cached frames (instruments files are
    static rows and cannot express it)."""
    cal = calendar()
    inst = QLIB / "instruments"
    inst.mkdir(parents=True, exist_ok=True)
    for arm in ("clean", "levkept"):
        f = META / ("universe_by_month_%s.csv" % arm)
        if not f.exists():
            print("[arms] missing %s" % f, flush=True)
            continue
        u = pd.read_csv(f)
        p = u[u["in_universe"] == 1]
        rows = []
        for sym, g in p.groupby("symbol"):
            ws = pd.Period(sorted(g["month"])[0], "M").start_time
            we = pd.Period(sorted(g["month"])[-1], "M").end_time.normalize()
            d0 = cal[cal >= ws].min()
            d1 = cal[cal <= we].max()
            if pd.isna(d0) or pd.isna(d1) or d0 > d1:
                continue
            rows.append((sym.upper(), d0.date(), d1.date()))
        rows.sort()
        (inst / ("crypto_pool_%s.txt" % arm)).write_text(
            "\n".join("%s\t%s\t%s" % r for r in rows) + "\n")
        print("[arms] %s: %d instruments -> %s" % (arm, len(rows), inst / ("crypto_pool_%s.txt" % arm)),
              flush=True)
        print("[arms] %s sample: %s" % (arm, rows[:2]), flush=True)


def stage_report(args) -> None:
    cal = calendar()
    cov = pd.read_csv(META / "symbol_coverage.csv")
    uni = pd.read_csv(META / "universe_by_month.csv")
    sizes = pd.read_csv(META / "universe_month_sizes.csv")
    seg = pd.read_csv(META / "universe_segments.csv")
    man = json.loads(META.joinpath("manifest.json").read_text())
    dd = pd.read_parquet(META / "daily_all.parquet").sort_values(["symbol", "date"])
    dd["date"] = pd.to_datetime(dd["date"])
    pool = uni[uni["in_universe"] == 1]

    n_raw = len(META.joinpath("raw_sha256.txt").read_text().splitlines())
    raw_bytes = sum(p.stat().st_size for p in RAW.rglob("*.zip"))
    n_monthly = len(list((RAW / "monthly").rglob("*.zip")))
    n_daily = len(list((RAW / "daily").rglob("*.zip")))
    planned_m = sum(len(v["monthly"]) for v in man["symbols"].values())
    planned_d = sum(len(v["daily"]) for v in man["symbols"].values())

    gaps = []
    for sym, g in dd.groupby("symbol"):
        d0, d1 = g["date"].min(), g["date"].max()
        span = (d1 - d0).days + 1
        have = g["date"].nunique()
        gaps.append({"symbol": sym, "start": d0.date(), "end": d1.date(),
                     "span_days": span, "have_days": have, "missing_days": span - have,
                     "missing_rate": (span - have) / span})
    gap = pd.DataFrame(gaps).sort_values("missing_days", ascending=False)
    pr = seg.merge(gap[["symbol", "missing_rate"]], on="symbol", how="left")

    dd["ret"] = dd.groupby("symbol")["close"].pct_change()
    r = dd["ret"].dropna()
    qs = r.abs().quantile([0.5, 0.99, 0.999]).to_dict()
    jump = dd[dd["ret"].abs() > 0.5][["symbol", "date", "close", "ret"]].copy()
    jump["abs_ret"] = jump["ret"].abs()
    jump = jump.sort_values("abs_ret", ascending=False)
    jump["base"] = jump["symbol"].str.slice(0, -4)
    jump["date"] = pd.to_datetime(jump["date"]).dt.date
    jump.to_csv(META / "jumps_over_50pct.csv", index=False)

    UP = {"BTCUP", "ETHUP", "BNBUP", "ADAUP", "DOTUP", "LINKUP", "XRPUP", "BCHUP", "LTCUP",
          "EOSUP", "TRXUP", "XLMUP", "XTZUP", "SXPUP", "YFIUP", "AAVEUP", "SUSHIUP",
          "1INCHUP", "FILUP", "UNIUP"}
    is_lev = jump["base"].str.endswith("DOWN") | jump["base"].isin(UP)
    nonlev = jump[~is_lev]
    lev_pool_syms = sorted({s for s in pool["symbol"].unique()
                            if s[:-4].endswith("DOWN") or s[:-4] in UP})

    cfg = json.loads((ROOT / "configs/crypto/crypto_universe.json").read_text())
    stab = pd.read_csv(META / "stablecoins_dropped.csv")["symbol"].tolist()
    nodata = (META / "symbols_no_data.txt").read_text().split() \
        if (META / "symbols_no_data.txt").exists() else []
    empty_rows = int((uni["symbol"].isna()).sum())
    months = sizes["month"]
    full = int((sizes["n_pool"] >= 100).sum())
    pct_of_thr = (r.abs() > 0.5).mean()

    L = []
    A = L.append
    A("# Phase D 加密货币数据体检报告 (Binance USDT 现货 1d)")
    A("")
    A(f"- 生成时间 (UTC): {pd.Timestamp.utcnow():%Y-%m-%d %H:%M}")
    A("- 数据源: data.binance.vision /data/spot/{monthly,daily}/klines/<SYM>/1d/")
    A(f"- manifest 生成: {man['generated_utc'][:19]} (S3 目录 {len(man['symbols'])} 个 USDT 交易对)")
    A(f"- 下载: 计划 monthly {planned_m} + daily <= {planned_d}; 实到 **{n_monthly}** monthly + "
      f"**{n_daily}** daily = **{n_raw}** 个 zip, **{raw_bytes/1e6:.1f} MB** ({raw_bytes/1e9:.3f} GB); "
      f"失败 0, daily 404(未发布) 35")
    A("- sha256 清单: data/crypto/meta/raw_sha256.txt")
    A(f"- 解析后 CSV: {len(list(CSVD.glob('*.csv')))} 个 / {len(dd)} 行 (data/crypto/csv/)")
    A("- Qlib: data/crypto/qlib_bin/ (calendars / features / instruments)")
    A("")
    A("## 1. 日历")
    A(f"- 起 **{cal[0].date()}** 止 **{cal[-1].date()}** 总天数 **{len(cal)}** (自然日连续, 365 天/年)")
    yrs = pd.Series(cal.year).value_counts().sort_index()
    A("- 每年天数: " + ", ".join(f"{y}:{c}" for y, c in yrs.items()))
    A("")
    A("## 2. 币种覆盖")
    A(f"- 现货 USDT 交易对 (S3 目录) 总数: **{len(cov)}**")
    A(f"- 有数据的币种: **{dd['symbol'].nunique()}**; 完全无数据: **{len(nodata)}**")
    if nodata:
        A("  - " + ", ".join(nodata[:15]) + (" ..." if len(nodata) > 15 else ""))
    A(f"- 曾进入月度池的币种: **{pool['symbol'].nunique()}**; 连续入池分段: **{len(seg)}**")
    A(f"- 月度池实例 (币 x 月): **{len(pool)}**")
    A("")
    A("## 3. 缺失率 / 无交易天数")
    A(f"- 各币自身上市区间内缺失率: 均值 **{gap['missing_rate'].mean()*100:.2f}%** "
      f"中位 **{gap['missing_rate'].median()*100:.2f}%** 最大 **{gap['missing_rate'].max()*100:.2f}%**")
    A(f"- 无交易日合计: **{int(gap['missing_days'].sum())}** 天 (全币种)")
    A("- 缺失最多的 5 个币 (基本都是稳定币对: 稳定币之间长期无成交, 属正常):")
    for x in gap.head(5).itertuples():
        A(f"  - {x.symbol}: {x.missing_days}/{x.span_days} 天 ({x.start}~{x.end}, {x.missing_rate*100:.2f}%)")
    A(f"- 池成员在其入池区间内缺失率: 均值 **{pr['missing_rate'].mean()*100:.2f}%** "
      f"最大 **{pr['missing_rate'].max()*100:.2f}%**")
    A("")
    A("## 4. 单日涨跌 > 50%")
    A(f"- 全样本日收益 |r| 分位: p50={qs[0.5]*100:.2f}% p99={qs[0.99]*100:.2f}% "
      f"p99.9={qs[0.999]*100:.2f}% max={r.abs().max()*100:.1f}%")
    A(f"- |r|>50% 记录 **{len(jump)}** 条 = {pct_of_thr*100:.4f}% of {len(r)} 个日收益, "
      f"涉及 {jump['symbol'].nunique()} 个币")
    A(f"- 阈值合理性 (实测校准): |r|=50% 正好是全样本的 **p{100*(1-pct_of_thr):.2f}** 分位, "
      f"落在 p99({qs[0.99]*100:.1f}%) 与 p99.9({qs[0.999]*100:.1f}%) 之间 —— 只命中极端尾部约 "
      f"{pct_of_thr*100:.2f}% 的样本, 不会把正常波动(p99 以内)误判为异常; "
      f"再往上提(如 100%)会漏掉大量真实暴跌日, 往下压(如 30%)则会把普通高波动日也纳入。"
      f"该清单**不删除任何数据**, 只作为需要人工复核的极端日清单交给下游。")
    A(f"- 成分说明: {len(jump)-len(nonlev)} 条来自**杠杆代币(BLVT, *UP/*DOWN)** 的反向拆分/合并, "
      f"其余 {len(nonlev)} 条来自真实币种。杠杆代币不属于可建仓的独立资产, "
      f"但当前池子里仍有 **{len(lev_pool_syms)}** 个 (见 §7 待决策项)。")
    A("")
    A("Top 10 (全体):")
    A("")
    A("| symbol | date | close | ret |")
    A("|---|---|---|---|")
    for x in jump.head(10).itertuples():
        A(f"| {x.symbol} | {x.date} | {x.close:.6g} | {x.ret*100:+.1f}% |")
    A("")
    A("Top 10 (剔除杠杆代币):")
    A("")
    A("| symbol | date | close | ret |")
    A("|---|---|---|---|")
    for x in nonlev.head(10).itertuples():
        A(f"| {x.symbol} | {x.date} | {x.close:.6g} | {x.ret*100:+.1f}% |")
    A("")
    A("- 完整清单: data/crypto/meta/jumps_over_50pct.csv")
    A("- 已知异常类型 (未修改数据, 仅登记): (a) 杠杆代币反向拆分 -> 单日 +10^6% 量级; "
      "(b) **ticker 复用**, 例如 LUNAUSDT 同时承载 2022-05 崩盘的旧 LUNA 与 2022-05-31 重新上架的 "
      "Terra 2.0 LUNA, 两段价格不可比 -> 产生虚假收益; 下游按币-段建模时需先按 "
      "meta/universe_segments.csv 切段, 或在每次跳变处断开收益链。")
    A("")
    A("## 5. 每月池子规模")
    A(f"- 月份数 **{len(months)}** ({months.iloc[0]} ~ {months.iloc[-1]})")
    A(f"- 规模 min/中位/mean/max = **{sizes['n_pool'].min()} / {sizes['n_pool'].median():.0f} / "
      f"{sizes['n_pool'].mean():.1f} / {sizes['n_pool'].max()}**; 满 100 的月份 **{full}/{len(months)}**")
    A(f"- 不足 100 的月份 {int((sizes['n_pool']<100).sum())} 个; 其中前 8 个是 2017-08 之前无任何数据, "
      f"其余是早期 USDT 交易对本来就少 (只有 BTC/ETH/BNB 等), 不是过滤过严:")
    off = sizes[sizes["n_pool"] < 100]
    A("  - " + ", ".join(f"{x.month}:{x.n_pool}" for x in off.itertuples()))
    A("")
    A("## 6. 稳定币剔除")
    A(f"- 配置清单 ({len(cfg['stablecoins'])} 个): " + ", ".join(cfg["stablecoins"]))
    A(f"- 样本中出现且被剔除的交易对: **{len(stab)}** 个")
    A("  - " + ", ".join(stab))
    A(f"- 注: 剔除清单里 PAXG/XAUT 是黄金代币而非稳定币, 列入是因为它们是商品凭证而非加密资产本身; "
      f"如需保留可在 configs/crypto/crypto_universe.json 里移除。")
    A("")
    A("## 7. 口径取舍与待决策项")
    A("- 入选窗口 = 当月首日前的 30 个自然日 [M_start-30, M_start-1], 不用当月数据 => 无前视偏差。")
    A("- 有效天数 = 窗口内 volume>0 的天数, 门槛 20。")
    A("- 成交额 = quote_volume 30 日求和 (USDT 计价成交额)。")
    A("- 池规模上限 100; 通过过滤不足 100 时按实际数量入池。")
    A("- factor = 1.0 (现货不复权)。")
    A("- 价格口径 = Binance archive 原生 UTC 日 K (00:00 开盘, 365 天连续)。")
    A("- 日历 = 所有币种日期并集。")
    A("- instruments 起止 = 首次入池月首交易日 ~ 最后入池月末交易日; 退出再入池的分段见 "
      "meta/universe_segments.csv。")
    A("- 月包结束超过 2 个月的币种视为已退市, 不回溯 daily 补齐 (影响可忽略: 这些币当月的窗口本就无数据)。")
    A(f"- universe_by_month.csv 中有 {empty_rows} 行 symbol 为空, 代表该月窗口内没有任何数据 "
      f"(2017-01..2017-08); 解析时跳过这些行即可。")
    A(f"- **待决策 (未自行处理)**: 池子里仍有 {len(lev_pool_syms)} 个杠杆代币 (BLVT), 它们不是可独立建仓"
      f"的资产且有反向拆分伪影; 是否在下一个 phase 把它们从池中剔除, 需产品侧确认。")
    out = ROOT / "data_report_crypto.md"
    out.write_text("\n".join(L) + "\n")
    print(f"[report] -> {out} ({len(L)} lines)", flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--works", type=int, default=32)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--csv-dir", default="")
    p.set_defaults(func=stage_dump)
    sub.add_parser("arms").set_defaults(func=stage_arms)
    sub.add_parser("instruments").set_defaults(func=stage_instruments)
    p = sub.add_parser("verify")
    p.add_argument("--symbols", default="")
    p.set_defaults(func=stage_verify)
    sub.add_parser("report").set_defaults(func=stage_report)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
