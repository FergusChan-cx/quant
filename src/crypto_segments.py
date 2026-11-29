#!/usr/bin/env python3
"""Ticker-reuse segmentation, leveraged-token quantification, universe arms, benchmark index.

Stage map (all outputs under data/crypto/)
  scan        detect asset-change events per symbol -> meta/ticker_reuse_candidates.csv
  split       rename reuse segments (LUNAUSDT -> LUNAUSDT / LUNAUSDT_v2), add true VWAP,
              write csv_seg/ (the qlib dump input) + meta/symbol_segments.csv
  universes   monthly top-100 per arm: meta/universe_by_month_clean.csv (no leveraged tokens,
              MAIN) and meta/universe_by_month_levkept.csv (spec-literal, SENSITIVITY)
  levreport   leveraged-token impact numbers -> meta/leveraged_tokens_impact.json
  bench       equal-weight pool index return series -> meta/benchmark_eqpool_<arm>.csv

Why the split: a ticker that is reused for a different asset (LUNAUSDT carried the crashed
LUNA and then the relaunched Terra 2.0 LUNA) makes  close(t)/close(t-1)  meaningless across
the hand-over. Renaming the later segment into its own instrument keeps the data (nothing is
deleted) while guaranteeing every single instrument's return chain is one asset.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/mnt/storage/chenxi/quant/project")
CRY = ROOT / "data" / "crypto"
META = CRY / "meta"
CSVD = CRY / "csv"
SEGD = CRY / "csv_seg"
DAILY = META / "daily_all.parquet"

# last-resort ratios: a >5x or <0.2x move across a >=3 day hole, or a >11x single-day move,
# cannot be a price move of one asset -- it is a different asset (or a token split) reusing
# the ticker. Thresholds are calibrated on the observed distribution, see scan output.
GAP_MIN_DAYS = 3
RATIO_UP = 5.0
RATIO_DN = 0.2
MEGA_RATIO = 11.0
LONG_GAP_DAYS = 60
BLVT_UP = {"BTCUP", "ETHUP", "BNBUP", "ADAUP", "DOTUP", "LINKUP", "XRPUP", "BCHUP", "LTCUP",
           "EOSUP", "TRXUP", "XLMUP", "XTZUP", "SXPUP", "YFIUP", "AAVEUP", "SUSHIUP",
           "1INCHUP", "FILUP", "UNIUP"}


def is_blvt(sym: str) -> bool:
    b = sym[:-4] if sym.endswith("USDT") else sym
    return b.endswith("DOWN") or b in BLVT_UP


def load_daily() -> pd.DataFrame:
    df = pd.read_parquet(DAILY)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["symbol", "date"])


# --------------------------------------------------------------------------- scan
def scan_events(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, g in df.groupby("symbol"):
        g = g.reset_index(drop=True)
        d = g["date"].values
        c = g["close"].values.astype(float)
        qv = g["quote_volume"].values.astype(float)
        for i in range(1, len(g)):
            gap = (d[i] - d[i - 1]) / np.timedelta64(1, "D")
            if gap <= 1 and not (c[i] / c[i - 1] >= MEGA_RATIO or c[i] / c[i - 1] <= 1 / MEGA_RATIO):
                continue
            ratio = float(c[i] / c[i - 1]) if c[i - 1] > 0 else np.nan
            qv_pre = float(np.median(qv[max(0, i - 10):i]))
            qv_post = float(np.median(qv[i:i + 10]))
            ev = None
            if gap <= 1:
                if ratio >= MEGA_RATIO or ratio <= 1 / MEGA_RATIO:
                    ev = "single_day_mega"
            elif gap >= GAP_MIN_DAYS and (ratio >= RATIO_UP or ratio <= RATIO_DN):
                ev = "gap_jump"
            elif gap >= LONG_GAP_DAYS:
                ev = "long_gap"
            if ev is None:
                continue
            restart = (qv_pre < 1e5) and (qv_post > 1e7)
            if is_blvt(sym):
                verdict = "leveraged_split" if ev in ("gap_jump", "single_day_mega") else "unclear"
            elif ev in ("gap_jump", "single_day_mega"):
                verdict = "ticker_reuse"
            elif ev == "long_gap" and restart:
                verdict = "ticker_reuse"
            else:
                verdict = "unclear"
            rows.append({
                "symbol": sym, "event": ev, "gap_days": int(gap),
                "prev_date": pd.Timestamp(d[i - 1]).date(), "next_date": pd.Timestamp(d[i]).date(),
                "close_before": float(c[i - 1]), "close_after": float(c[i]), "ratio": ratio,
                "ret_pct": (ratio - 1) * 100, "qv_med_10d_before": qv_pre,
                "qv_med_10d_after": qv_post, "volume_restart": bool(restart),
                "verdict": verdict})
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    return ev.sort_values("ratio", ascending=False)


def stage_scan(args) -> None:
    df = load_daily()
    ev = scan_events(df)
    out = META / "ticker_reuse_candidates.csv"
    ev.to_csv(out, index=False, float_format="%.10g")
    print(f"[scan] symbols={df['symbol'].nunique()} rows={len(df)} events={len(ev)} -> {out}", flush=True)
    if ev.empty:
        return
    print(ev["verdict"].value_counts().to_string(), flush=True)
    print(ev["event"].value_counts().to_string(), flush=True)
    conf = ev[ev["verdict"] != "unclear"]
    print(f"[scan] confirmed-for-split events: {len(conf)} across {conf['symbol'].nunique()} symbols; "
          f"ticker_reuse {int((conf['verdict']=='ticker_reuse').sum())} symbols "
          f"{conf[conf['verdict']=='ticker_reuse']['symbol'].nunique()}, "
          f"leveraged_split {int((conf['verdict']=='leveraged_split').sum())}", flush=True)
    print("[scan] top 15 by ratio:", flush=True)
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        print(ev.head(15)[["symbol", "event", "gap_days", "prev_date", "next_date",
                           "close_before", "close_after", "ret_pct", "verdict"]].to_string(index=False),
              flush=True)
    tu = ev[ev["verdict"] == "ticker_reuse"]
    print("[scan] ticker_reuse symbols:", flush=True)
    print(sorted(tu["symbol"].unique()) if len(tu) else [], flush=True)


# -------------------------------------------------------------------------- split
def stage_split(args) -> None:
    ev = pd.read_csv(META / "ticker_reuse_candidates.csv")
    cut = ev[ev["verdict"].isin(["ticker_reuse", "leveraged_split"])]
    bounds: dict[str, list[str]] = {}
    for r in cut.itertuples():
        bounds.setdefault(r.symbol, []).append(str(r.prev_date))
    for s in bounds:
        bounds[s] = sorted(set(bounds[s]))

    SEGD.mkdir(parents=True, exist_ok=True)
    for f in SEGD.glob("*.csv"):
        f.unlink()
    seg_rows, parts = [], []
    for path in sorted(CSVD.glob("*.csv")):
        sym = path.stem
        df = pd.read_csv(path)
        if df.empty:
            continue
        dates = pd.to_datetime(df["date"])
        # true VWAP: Binance gives base volume and quote volume, so quote/base is exact
        vol = df["volume"].astype(float)
        qv = df["quote_volume"].astype(float)
        df["vwap"] = np.where(vol > 0, qv / vol.replace(0, np.nan), df["close"].astype(float))
        df["vwap"] = df["vwap"].fillna(df["close"].astype(float))
        cuts = bounds.get(sym, [])
        edges = [pd.Timestamp(c) for c in cuts]
        seg_id = 1
        start_i = 0
        segs = []
        for e in edges:
            j = int((dates <= e).sum()) - 1
            if j < start_i:
                continue
            segs.append((start_i, j))
            start_i = j + 1
        segs.append((start_i, len(df) - 1))
        segs = [(a, b) for a, b in segs if b >= a]
        for k, (a, b) in enumerate(segs):
            name = sym if k == 0 else "%s_v%d" % (sym, k + 1)
            sub = df.iloc[a:b + 1].copy()
            sub["date"] = dates.iloc[a:b + 1].dt.strftime("%Y-%m-%d")
            sub = sub[["date", "open", "high", "low", "close", "volume", "quote_volume", "vwap", "factor"]]
            sub.to_csv(SEGD / (name + ".csv"), index=False)
            seg_rows.append({"base_symbol": sym, "seg_symbol": name,
                             "start": str(dates.iloc[a].date()), "end": str(dates.iloc[b].date()),
                             "n_days": int(b - a + 1), "n_segments_for_symbol": len(segs)})
            parts.append(sub.assign(symbol=name))
    seg = pd.DataFrame(seg_rows).sort_values(["base_symbol", "start"])
    seg.to_csv(META / "symbol_segments.csv", index=False)
    big = pd.concat(parts, ignore_index=True)
    big["date"] = pd.to_datetime(big["date"])
    for c in ("open", "high", "low", "close", "volume", "quote_volume", "vwap"):
        big[c] = big[c].astype(float)
    big.to_parquet(META / "daily_all_seg.parquet", index=False)
    split = seg[seg["seg_symbol"] != seg["base_symbol"]]
    print(f"[split] base_symbols={seg['base_symbol'].nunique()} seg_symbols={seg['seg_symbol'].nunique()} "
          f"rows={len(big)} -> {SEGD}", flush=True)
    print(f"[split] renamed segments={len(split)} on {split['base_symbol'].nunique()} symbols", flush=True)
    print(split[["base_symbol", "seg_symbol", "start", "end", "n_days"]].to_string(index=False), flush=True)
    # before / after evidence: largest single-day return of one instrument
    def maxret(frame, col="symbol"):
        frame = frame.sort_values([col, "date"])
        r = frame.groupby(col)["close"].pct_change()
        i = r.abs().idxmax()
        return float(r.loc[i]), frame.loc[i, "symbol"], str(frame.loc[i, "date"].date())
    b = maxret(load_daily())
    a = maxret(big)
    print(f"[split] max |1-day return| BEFORE split: {b[0]*100:.1f}% ({b[1]} {b[2]})", flush=True)
    print(f"[split] max |1-day return| AFTER  split: {a[0]*100:.1f}% ({a[1]} {a[2]})", flush=True)


# ---------------------------------------------------------------------- universes
def load_cfg() -> dict:
    return json.loads((ROOT / "configs/crypto/crypto_universe.json").read_text())


def monthly_pool(df: pd.DataFrame, cfg: dict, drop_blvt: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    top_n, win, mdays = cfg["top_n"], cfg["window_days"], cfg["min_valid_days"]
    stables = {s.upper() for s in cfg["stablecoins"]}
    last = pd.Timestamp(df["date"].max()).normalize()
    months = pd.period_range(pd.Timestamp(cfg["start_month"]), last.to_period("M"), freq="M")
    rows, sizes = [], []
    for per in months:
        ws, we = per.start_time - pd.Timedelta(days=win), per.start_time - pd.Timedelta(days=1)
        w = df[(df["date"] >= ws) & (df["date"] <= we)]
        if w.empty:
            continue
        g = w.groupby("symbol").agg(qv=("quote_volume", "sum"),
                                    vd=("volume", lambda s: int((s > 0).sum()))).reset_index()
        g["base"] = g["symbol"].str.replace(r"_v\d+$", "", regex=True).str.slice(0, -4)
        is_blvt = g["base"].map(lambda b: isinstance(b, str) and (b.endswith("DOWN") or b in BLVT_UP))
        keep = (g["vd"] >= mdays) & (g["qv"] > 0) & (~g["base"].isin(stables))
        if drop_blvt:
            keep = keep & (~is_blvt)
        g = g[keep].sort_values("qv", ascending=False)
        pool = set(g.head(top_n)["symbol"])
        for r in g.itertuples():
            rows.append({"month": str(per), "symbol": r.symbol, "quote_volume_30d": float(r.qv),
                         "valid_days": int(r.vd), "in_universe": int(r.symbol in pool)})
        sizes.append({"month": str(per), "n_pool": len(pool), "n_candidates": int(len(g)),
                      "note": "" if len(pool) >= top_n else "only %d passed filters" % len(pool)})
    return pd.DataFrame(rows), pd.DataFrame(sizes)


def stage_universes(args) -> None:
    cfg = load_cfg()
    df = pd.read_parquet(META / "daily_all_seg.parquet")
    out = {}
    for arm, drop in (("levkept", False), ("clean", True)):
        u, s = monthly_pool(df, cfg, drop)
        u.to_csv(META / ("universe_by_month_%s.csv" % arm), index=False, float_format="%.6f")
        s.to_csv(META / ("universe_month_sizes_%s.csv" % arm), index=False)
        out[arm] = {"months": len(s), "rows": len(u), "in_pool": int(u["in_universe"].sum()),
                    "pool_min": int(s["n_pool"].min()), "pool_med": float(s["n_pool"].median()),
                    "pool_max": int(s["n_pool"].max()),
                    "months_full": int((s["n_pool"] >= cfg["top_n"]).sum()),
                    "months_below": int((s["n_pool"] < cfg["top_n"]).sum()),
                    "distinct_symbols": int(u[u["in_universe"] == 1]["symbol"].nunique())}
        print(f"[universes] {arm}: {json.dumps(out[arm])}", flush=True)
    (META / "universe_arms.json").write_text(json.dumps(out, indent=2))
    a = pd.read_csv(META / "universe_month_sizes_levkept.csv").set_index("month")["n_pool"]
    b = pd.read_csv(META / "universe_month_sizes_clean.csv").set_index("month")["n_pool"]
    d = (a - b)
    print("[universes] size delta (levkept - clean): max %d, mean %.2f, months with delta>0: %d / %d"
          % (int(d.max()), float(d.mean()), int((d > 0).sum()), len(d)), flush=True)
    print("[universes] months whose clean pool falls below 100 that were full in levkept: %s"
          % (sorted(b[(b < 100) & (a >= 100)].index.tolist())[:40],), flush=True)


# ---------------------------------------------------------------------- levreport
def stage_levreport(args) -> None:
    seg = pd.read_parquet(META / "daily_all_seg.parquet")
    cfg = load_cfg()
    pools = {}
    for arm in ("levkept", "clean"):
        u = pd.read_csv(META / ("universe_by_month_%s.csv" % arm))
        pools[arm] = u[u["in_universe"] == 1]
    lk = pools["levkept"].copy()
    lk["base"] = lk["symbol"].str.replace(r"_v\d+$", "", regex=True).str.slice(0, -4)
    lk["blvt"] = lk["base"].apply(lambda b: b.endswith("DOWN") or b in BLVT_UP)
    tot_months = lk["month"].nunique()
    blvt_months = lk[lk["blvt"]]["month"].nunique()
    blvt_syms = sorted(lk[lk["blvt"]]["symbol"].unique())
    inst_lk, inst_all = int(lk["blvt"].sum()), len(lk)
    # effect on pool size if removed (recompute: clean arm already does it, compare month by month)
    sz_lk = pd.read_csv(META / "universe_month_sizes_levkept.csv").set_index("month")["n_pool"]
    sz_cl = pd.read_csv(META / "universe_month_sizes_clean.csv").set_index("month")["n_pool"]
    below = sz_cl[(sz_cl < cfg["top_n"]) & (sz_lk >= cfg["top_n"])]
    # contribution to extreme returns, measured on pool rows only
    seg = seg.sort_values(["symbol", "date"])
    seg["ret"] = seg.groupby("symbol")["close"].pct_change()
    seg["month"] = seg["date"].dt.to_period("M").astype(str)
    pool_rows = seg.merge(lk[["month", "symbol"]], on=["month", "symbol"], how="inner")
    pr = pool_rows.copy()
    pr["blvt"] = pr["symbol"].str.replace(r"_v\d+$", "", regex=True).str.slice(0, -4).apply(
        lambda b: b.endswith("DOWN") or b in BLVT_UP)
    r = pr["ret"].dropna()
    j50 = pr[pr["ret"].abs() > 0.5]
    top1 = pr[pr["ret"] >= r.quantile(0.99)]
    bot1 = pr[pr["ret"] <= r.quantile(0.01)]
    res = {
        "blvt_symbols_in_levkept_pool": blvt_syms,
        "n_blvt_symbols_in_pool": len(blvt_syms),
        "months_total": int(tot_months),
        "months_with_at_least_one_blvt": int(blvt_months),
        "months_with_blvt_share": float(blvt_months / tot_months),
        "blvt_pool_instances": inst_lk,
        "pool_instances_total": inst_all,
        "blvt_instance_share": float(inst_lk / inst_all),
        "pool_size_levkept_min_med_max": [int(sz_lk.min()), float(sz_lk.median()), int(sz_lk.max())],
        "pool_size_clean_min_med_max": [int(sz_cl.min()), float(sz_cl.median()), int(sz_cl.max())],
        "months_clean_below_100_that_were_full": below.to_dict(),
        "n_such_months": int(len(below)),
        "jumps_over_50pct_pool_rows": int(len(j50)),
        "jumps_over_50pct_blvt": int(j50["blvt"].sum()),
        "jumps_over_50pct_blvt_share": float(j50["blvt"].mean()) if len(j50) else None,
        "pool_rows": int(len(pr)),
        "pool_rows_blvt": int(pr["blvt"].sum()),
        "ret_mean_blvt": float(pr.loc[pr["blvt"], "ret"].mean()),
        "ret_mean_nonblvt": float(pr.loc[~pr["blvt"], "ret"].mean()),
        "ret_std_blvt": float(pr.loc[pr["blvt"], "ret"].std()),
        "ret_std_nonblvt": float(pr.loc[~pr["blvt"], "ret"].std()),
        "share_of_top1pct_that_is_blvt": float(top1["blvt"].mean()) if len(top1) else None,
        "share_of_bottom1pct_that_is_blvt": float(bot1["blvt"].mean()) if len(bot1) else None,
        "blvt_share_of_pool_rows": float(pr["blvt"].mean()),
    }
    (META / "leveraged_tokens_impact.json").write_text(json.dumps(res, indent=2, default=str))
    print("[levreport] " + json.dumps(res, indent=2, default=str), flush=True)


# -------------------------------------------------------------------------- bench
def stage_bench(args) -> None:
    seg = pd.read_parquet(META / "daily_all_seg.parquet").sort_values(["symbol", "date"])
    seg["ret"] = seg.groupby("symbol")["close"].pct_change()
    for arm in ("clean", "levkept"):
        u = pd.read_csv(META / ("universe_by_month_%s.csv" % arm))
        p = u[u["in_universe"] == 1][["month", "symbol"]]
        m = seg.assign(month=seg["date"].dt.to_period("M").astype(str)).merge(
            p, on=["month", "symbol"], how="inner")
        daily = m.groupby("date")["ret"].mean().dropna().sort_index()
        lvl = (1 + daily).cumprod() * 1000.0
        lvl.to_frame("eqpool_level").to_csv(META / ("benchmark_eqpool_%s.csv" % arm),
                                            float_format="%.10f")
        print(f"[bench] {arm}: days={len(daily)} {daily.index.min().date()}..{daily.index.max().date()} "
              f"ann_return={(1+daily).prod()**(365/len(daily))-1:.4f} ann_vol={daily.std()*np.sqrt(365):.4f}",
              flush=True)


def stage_qbench(args) -> None:
    """Materialise the equal-weight pool index as a real qlib instrument so the backtester's
    own benchmark machinery lines it up with the strategy (qlib refuses benchmark=None: it
    silently falls back to the region default index, which does not exist in this dump)."""
    days = pd.to_datetime((CRY / "qlib_bin" / "calendars" / "day.txt").read_text().split())
    feats = CRY / "qlib_bin" / "features"
    inst = CRY / "qlib_bin" / "instruments"
    for arm in ("clean", "levkept"):
        lvl = pd.read_csv(META / ("benchmark_eqpool_%s.csv" % arm), parse_dates=["date"])
        lvl = lvl.set_index("date")["eqpool_level"].astype(float)
        s = lvl.reindex(days).ffill().bfill()
        code = "EQPOOL_%s" % arm.upper()
        d = feats / code.lower()
        d.mkdir(parents=True, exist_ok=True)
        # qlib bin layout = one 4-byte zero header + one float32 per calendar slot,
        # starting at the instrument's start date. Writing the level and a slot counter
        # interleaved (the earlier 2N layout) made qlib read value,counter,value,counter...,
        # i.e. a benchmark series whose daily returns were unrelated to the pool.
        buf = np.concatenate([np.zeros(1, dtype="<f4"), s.values.astype("<f4")])
        buf.astype("<f4").tofile(d / "close.day.bin")
        (inst / ("eqpool_%s.txt" % arm)).write_text(
            "%s\t%s\t%s\n" % (code, days[0].date(), days[-1].date()))
        print("[qbench] %s -> %s (%d days, level %.2f..%.2f)"
              % (code, d / "close.day.bin", len(days), float(s.iloc[0]), float(s.iloc[-1])),
              flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    for s, f in (("scan", stage_scan), ("split", stage_split), ("universes", stage_universes),
                 ("levreport", stage_levreport), ("bench", stage_bench),
                 ("qbench", stage_qbench)):
        sub.add_parser(s).set_defaults(func=f)
    a = ap.parse_args()
    a.func(a)
