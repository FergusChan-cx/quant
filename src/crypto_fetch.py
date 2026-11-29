#!/usr/bin/env python3
"""Step 1 Phase D - Binance spot USDT daily klines ingestion (data only, no modelling).

Stages
  list      S3 key manifest: every USDT spot pair on data.binance.vision
            (monthly 1d archives, plus the daily tail after the last monthly one)
  download  idempotent fetch of every archive into data/crypto/raw/
  parse     de-duplicate + normalise into per-symbol CSV (qlib dump_bin input)
  universe  monthly dynamic pool by trailing-30d quote_volume (spec 2.3)
  sha       original archive inventory: count / bytes / sha256 manifest

Rules honoured here
  * at least 0.2 s between any two HTTP requests (global pacer, single lock)
  * total downloaded bytes hard-capped at 40 GiB
  * already-present archives are skipped (resumable, idempotent)
  * .CHECKSUM sidecars are NOT downloaded (they are not part of the data)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
import requests

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision"
ROOT = Path("/mnt/storage/chenxi/quant/project")
CRY = ROOT / "data" / "crypto"
META = CRY / "meta"
RAW = CRY / "raw"
CSVD = CRY / "csv"

MANIFEST = META / "manifest.json"
DAILY_ALL = META / "daily_all.parquet"

MIN_INTERVAL = 0.20          # seconds between two requests, global
MAX_BYTES = 40 * 1024**3     # hard download cap
MAX_DAILY_GAP = 62           # max days back-filled from daily archives, per symbol
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_base", "taker_buy_quote", "ignore"]
FIELDS = ["open", "high", "low", "close", "volume", "quote_volume"]


class Pacer:
    """Global token pacer: no two requests start closer than MIN_INTERVAL apart."""

    def __init__(self, interval: float = MIN_INTERVAL):
        self.interval = interval
        self.lock = threading.Lock()
        self.next_t = 0.0
        self.count = 0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_t)
            self.next_t = slot + self.interval
            self.count += 1
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def utc_today() -> datetime:
    return datetime.now(timezone.utc)


def yesterday() -> datetime.date:
    return (utc_today() - timedelta(days=1)).date()


def month_end(ym: str) -> datetime.date:
    y, m = int(ym[:4]), int(ym[5:7])
    nxt = datetime(y + (m == 12), 1 if m == 12 else m + 1, 1).date()
    return nxt - timedelta(days=1)


# --------------------------------------------------------------------------- S3
def _s3_get(session: requests.Session, pacer: Pacer, prefix: str, marker: str = "",
            delimiter: str | None = None) -> ET.Element:
    params = {"prefix": prefix, "max-keys": "1000"}
    if delimiter is not None:
        params["delimiter"] = delimiter
    if marker:
        params["marker"] = marker
    url = S3 + "?" + "&".join(f"{k}={requests.utils.quote(str(v), safe='')}"
                              for k, v in params.items())
    last = None
    for attempt in range(3):
        pacer.wait()
        try:
            r = session.get(url, timeout=90)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            return ET.fromstring(r.text)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1 + 2 * attempt)
    raise RuntimeError(f"S3 listing failed for {prefix!r}: {last}")


def s3_common_prefixes(session: requests.Session, pacer: Pacer, prefix: str) -> list[str]:
    out: list[str] = []
    marker = ""
    while True:
        root = _s3_get(session, pacer, prefix, marker, delimiter="/")
        for cp in root.iter():
            if cp.tag.endswith("CommonPrefixes"):
                for ch in cp:
                    if ch.tag.endswith("Prefix"):
                        out.append(ch.text)
        trunc = (root.findtext(".//{*}IsTruncated") or "").lower() == "true"
        marker = root.findtext(".//{*}NextMarker") or ""
        if not trunc or not marker:
            return out


def s3_list_keys(session: requests.Session, pacer: Pacer, prefix: str) -> list[str]:
    out: list[str] = []
    marker = ""
    while True:
        root = _s3_get(session, pacer, prefix, marker, delimiter=None)
        for el in root.iter():
            if el.tag.endswith("Contents"):
                for ch in el:
                    if ch.tag.endswith("Key"):
                        out.append(ch.text)
        trunc = (root.findtext(".//{*}IsTruncated") or "").lower() == "true"
        marker = root.findtext(".//{*}NextMarker") or ""
        if not trunc or not marker:
            return out


# ------------------------------------------------------------------------- list
def stage_list(args) -> None:
    META.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    pacer = Pacer()
    t0 = time.time()

    prefixes = s3_common_prefixes(session, pacer, "data/spot/monthly/klines/")
    all_syms = sorted({p.rstrip("/").split("/")[-1] for p in prefixes})
    usdt = [s for s in all_syms if s.endswith("USDT")]
    non_ascii = [s for s in usdt if not s.isascii()]
    usdt = [s for s in usdt if s.isascii()]
    print(f"[list] symbol_dirs_total={len(all_syms)} usdt={len(usdt)} "
          f"dropped_non_ascii={len(non_ascii)} {non_ascii[:6]}", flush=True)

    yday = yesterday()
    mon_re = re.compile(r"-1d-(\d{4}-\d{2})\.zip$")
    day_re = re.compile(r"-1d-(\d{4}-\d{2}-\d{2})\.zip$")
    out: dict[str, dict] = {}
    n_mon = n_day = 0
    for i, sym in enumerate(usdt, 1):
        keys = [k for k in s3_list_keys(session, pacer,
                                       f"data/spot/monthly/klines/{sym}/1d/")
                if k.endswith(".zip")]
        months = sorted({m.group(1) for k in keys if (m := mon_re.search(k))})
        monthly = sorted(k.split("/")[-1] for k in keys)
        daily: list[str] = []
        if months:
            gap_start = month_end(months[-1]) + timedelta(days=1)
            gap_days = (yday - gap_start).days + 1
            if gap_days > MAX_DAILY_GAP:
                print(f"[list] WARN {sym} monthly ends {months[-1]}, gap {gap_days}d "
                      f"> {MAX_DAILY_GAP}; only the last {MAX_DAILY_GAP} days back-filled",
                      flush=True)
                gap_start = yday - timedelta(days=MAX_DAILY_GAP - 1)
            d = gap_start
            while d <= yday:
                daily.append(f"{sym}-1d-{d.isoformat()}.zip")
                d += timedelta(days=1)
        else:
            d = yday - timedelta(days=MAX_DAILY_GAP - 1)
            while d <= yday:
                daily.append(f"{sym}-1d-{d.isoformat()}.zip")
                d += timedelta(days=1)
        out[sym] = {"monthly": monthly, "daily": daily,
                    "last_month": months[-1] if months else None}
        n_mon += len(monthly)
        n_day += len(daily)
        if i % 100 == 0:
            print(f"[list] {i}/{len(usdt)} since={time.time()-t0:.0f}s "
                  f"req={pacer.count}", flush=True)

    MANIFEST.write_text(json.dumps({"generated_utc": utc_today().isoformat(),
                                    "min_interval_s": MIN_INTERVAL,
                                    "max_daily_gap_days": MAX_DAILY_GAP,
                                    "symbols": out}))
    months_hist = sorted({v["last_month"] for v in out.values() if v["last_month"]})
    print(f"[list] DONE symbols={len(out)} monthly_files={n_mon} daily_files={n_day} "
          f"req={pacer.count} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[list] last_monthly_month distribution: min={months_hist[0]} "
          f"max={months_hist[-1]}", flush=True)


# --------------------------------------------------------------------- download
def local_path(kind: str, sym: str, fname: str) -> Path:
    return RAW / kind / sym / fname


def stage_download(args) -> None:
    man = json.loads(MANIFEST.read_text())["symbols"]
    syms = sorted(man)
    if args.symbols:
        syms = [s for s in syms if s in set(args.symbols.split(","))]

    pacer = Pacer()
    lock = threading.Lock()
    st = {"bytes": 0, "ok": 0, "fail": 0, "miss": 0, "errs": [], "stop": False}
    t0 = time.time()
    sessions = [requests.Session() for _ in range(args.workers)]

    def fetch(session: requests.Session, kind: str, sym: str, fname: str) -> bool:
        """Return True when the archive exists locally afterwards (fresh or cached)."""
        p = local_path(kind, sym, fname)
        if p.exists() and p.stat().st_size > 0:
            return True
        url = f"{DL}/data/spot/{kind}/klines/{sym}/1d/{fname}"
        last_exc = None
        for attempt in range(3):
            with lock:
                if st["stop"]:
                    return False
                if st["bytes"] > MAX_BYTES:
                    st["stop"] = True
                    return False
            pacer.wait()
            try:
                r = session.get(url, timeout=90)
                if r.status_code == 404:
                    with lock:
                        st["miss"] += 1
                    return False
                r.raise_for_status()
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(p.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(p)
                with lock:
                    st["bytes"] += len(r.content)
                    st["ok"] += 1
                    n = st["ok"]
                if n % 2000 == 0:
                    el = time.time() - t0
                    with lock:
                        print(f"[download] ok={st['ok']} miss404={st['miss']} fail={st['fail']} "
                              f"{st['bytes']/1e6:.1f}MB rate={st['ok']/el:.2f}/s "
                              f"elapsed={el:.0f}s", flush=True)
                return True
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(1 + 2 * attempt)
        with lock:
            st["fail"] += 1
            if len(st["errs"]) < 200:
                st["errs"].append(f"{kind} {sym} {fname} :: {last_exc}")
        return False

    # ---- monthly pass -----------------------------------------------------
    mtasks = [("monthly", s, f) for s in syms for f in man[s]["monthly"]
              if f.endswith(".zip") and not f.endswith(".CHECKSUM")]
    todo = [t for t in mtasks if not (local_path(*t).exists() and local_path(*t).stat().st_size > 0)]
    print(f"[download] monthly total={len(mtasks)} cached={len(mtasks)-len(todo)} "
          f"to_fetch={len(todo)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch, sessions[i % args.workers], *t) for i, t in enumerate(todo)]
        for f in as_completed(futs):
            f.result()
    el = time.time() - t0
    print(f"[download] monthly DONE ok={st['ok']} miss404={st['miss']} fail={st['fail']} "
          f"bytes={st['bytes']} ({st['bytes']/1e9:.3f} GB) elapsed={el:.0f}s", flush=True)

    # ---- daily tail pass (newest first, early stop on dead symbols) --------
    if args.with_daily:
        cutoff = args.daily_min_month or (
            pd.Timestamp(yesterday()) - pd.DateOffset(months=2)).strftime("%Y-%m")
        cand = [s for s in syms
                if man[s]["daily"] and (man[s]["last_month"] or "") >= cutoff]
        print(f"[download] daily candidates={len(cand)} (last_month >= {cutoff}), "
              f"stop_after_{args.daily_stop}_consecutive_misses", flush=True)

        def fill_symbol(session: requests.Session, sym: str) -> None:
            miss = 0
            for f in reversed(man[sym]["daily"]):        # newest first
                got = fetch(session, "daily", sym, f)
                miss = 0 if got else miss + 1
                if miss >= args.daily_stop:
                    return

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fill_symbol, sessions[i % args.workers], s)
                    for i, s in enumerate(cand)]
            for f in as_completed(futs):
                f.result()
        print(f"[download] daily DONE candidates={len(cand)} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

    el = time.time() - t0
    print(f"[download] ALL DONE ok={st['ok']} miss404={st['miss']} fail={st['fail']} "
          f"bytes={st['bytes']} ({st['bytes']/1e9:.3f} GB) elapsed={el:.0f}s "
          f"capped={st['stop']}", flush=True)
    if st["errs"]:
        (META / "download_errors.txt").write_text("\n".join(st["errs"]) + "\n")
        print(f"[download] {len(st['errs'])} errors -> {META/'download_errors.txt'}", flush=True)


# ------------------------------------------------------------------------ parse
def read_zip(path: Path) -> pd.DataFrame | None:
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                return None
            with zf.open(names[0]) as fh:
                df = pd.read_csv(fh, header=None, names=KLINE_COLS)
    except zipfile.BadZipFile:
        return None
    if df.empty:
        return None
    if isinstance(df.iloc[0]["open_time"], str):
        df = df.iloc[1:].reset_index(drop=True)
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    df = df[ot.notna()].copy()
    ot = ot[ot.notna()]
    if df.empty:
        return None
    secs = ot.where(ot < 1e14, ot / 1e6)
    secs = secs.where(secs < 1e11, secs / 1e3)
    df["date"] = pd.to_datetime(secs.round().astype("int64"), unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    keep = ["date"] + FIELDS
    df = df[keep].copy()
    for c in FIELDS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def stage_parse(args) -> None:
    CSVD.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST.read_text())["symbols"]
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp(yesterday()) + pd.Timedelta(hours=23, minutes=59)
    syms = sorted(man)
    if args.symbols:
        syms = [s for s in syms if s in set(args.symbols.split(","))]

    parts, summary, corrupt, nodata = [], [], [], []
    t0 = time.time()
    for i, sym in enumerate(syms, 1):
        frames, present = [], 0
        for kind in ("monthly", "daily"):
            for f in man[sym][kind]:
                p = local_path(kind, sym, f)
                if not p.exists():
                    continue
                present += 1
                d = read_zip(p)
                if d is None:
                    corrupt.append(str(p))
                    continue
                frames.append(d)
        if not frames:
            nodata.append(sym)
            summary.append({"symbol": sym, "files": present, "rows": 0,
                            "start": None, "end": None})
            continue
        df = pd.concat(frames, ignore_index=True)
        df = df.dropna(subset=["date", "close"])
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        if df.empty:
            nodata.append(sym)
            summary.append({"symbol": sym, "files": present, "rows": 0,
                            "start": None, "end": None})
            continue
        out = df.copy()
        out["factor"] = 1.0
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        out = out[["date", "open", "high", "low", "close", "volume", "quote_volume", "factor"]]
        out.to_csv(CSVD / f"{sym}.csv", index=False)
        parts.append(df.assign(symbol=sym))
        summary.append({"symbol": sym, "files": present, "rows": int(len(out)),
                        "start": out["date"].iloc[0], "end": out["date"].iloc[-1]})
        if i % 100 == 0:
            print(f"[parse] {i}/{len(syms)} {time.time()-t0:.0f}s", flush=True)

    pd.DataFrame(summary).to_csv(META / "symbol_coverage.csv", index=False)
    if parts:
        big = pd.concat(parts, ignore_index=True)
        big = big[["symbol", "date", "open", "high", "low", "close", "volume", "quote_volume"]]
        big.to_parquet(DAILY_ALL, index=False)
        print(f"[parse] daily_all rows={len(big)} symbols={big['symbol'].nunique()} -> {DAILY_ALL}",
              flush=True)
    if corrupt:
        (META / "corrupt_zips.txt").write_text("\n".join(corrupt) + "\n")
    if nodata:
        (META / "symbols_no_data.txt").write_text("\n".join(nodata) + "\n")
    print(f"[parse] DONE symbols_in={len(syms)} written={len(parts)} "
          f"corrupt={len(corrupt)} no_data={len(nodata)}", flush=True)


# --------------------------------------------------------------------- universe
def load_cfg() -> dict:
    p = ROOT / "configs" / "crypto" / "crypto_universe.json"
    return json.loads(p.read_text())


def stage_universe(args) -> None:
    cfg = load_cfg()
    top_n, win, min_days = cfg["top_n"], cfg["window_days"], cfg["min_valid_days"]
    stables = {s.upper() for s in cfg["stablecoins"]}

    df = pd.read_parquet(DAILY_ALL)
    df = df.sort_values(["symbol", "date"])
    print(f"[universe] rows={len(df)} symbols={df['symbol'].nunique()} "
          f"range={df['date'].min().date()}..{df['date'].max().date()}", flush=True)

    last = pd.Timestamp(df["date"].max()).normalize()
    months = pd.period_range(pd.Timestamp(cfg["start_month"]), last.to_period("M"), freq="M")

    rows: list[dict] = []
    sizes: list[dict] = []
    dropped_stable: set[str] = set()
    for per in months:
        ws = per.start_time - pd.Timedelta(days=win)
        we = per.start_time - pd.Timedelta(days=1)
        w = df[(df["date"] >= ws) & (df["date"] <= we)]
        if w.empty:
            rows.append({"month": str(per), "symbol": "", "quote_volume_30d": 0.0,
                         "valid_days": 0, "in_universe": 0})
            sizes.append({"month": str(per), "n_pool": 0, "n_candidates": 0, "note": "no data"})
            continue
        g = w.groupby("symbol").agg(qv=("quote_volume", "sum"),
                                    vd=("volume", lambda s: int((s > 0).sum())))
        g = g.reset_index()
        g["base"] = g["symbol"].str.slice(0, -4)
        is_stable = g["base"].isin(stables)
        dropped_stable |= set(g.loc[is_stable & (g["qv"] > 0), "symbol"])
        elig = g[(~is_stable) & (g["vd"] >= min_days) & (g["qv"] > 0)].copy()
        elig = elig.sort_values("qv", ascending=False)
        pool = set(elig.head(top_n)["symbol"])
        g = g[g["qv"] > 0].sort_values("qv", ascending=False)
        for r in g.itertuples():
            rows.append({"month": str(per), "symbol": r.symbol,
                         "quote_volume_30d": float(r.qv), "valid_days": int(r.vd),
                         "in_universe": int(r.symbol in pool)})
        sizes.append({"month": str(per), "n_pool": len(pool),
                      "n_candidates": int(len(g)),
                      "note": "" if len(pool) >= top_n else f"only {len(pool)} passed filters"})

    uni = pd.DataFrame(rows)
    out = META / "universe_by_month.csv"
    uni.to_csv(out, index=False, float_format="%.6f")
    sz = pd.DataFrame(sizes)
    sz.to_csv(META / "universe_month_sizes.csv", index=False)
    pd.Series(sorted(dropped_stable)).to_csv(META / "stablecoins_dropped.csv",
                                             index=False, header=["symbol"])
    print(f"[universe] months={len(months)} rows={len(uni)} "
          f"in_pool_total={int(uni['in_universe'].sum())}", flush=True)
    print(f"[universe] pool size min={sz['n_pool'].min()} med={sz['n_pool'].median():.0f} "
          f"max={sz['n_pool'].max()} -> {out}", flush=True)
    print(f"[universe] stablecoin symbols dropped={len(dropped_stable)}", flush=True)


# -------------------------------------------------------------------------- sha
def stage_sha(args) -> None:
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.suffix == ".zip")
    total = 0
    lines = []
    for p in files:
        b = p.read_bytes()
        total += len(b)
        lines.append(f"{hashlib.sha256(b).hexdigest()}  {p.relative_to(RAW)}")
    out = META / "raw_sha256.txt"
    out.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"[sha] files={len(files)} total_bytes={total} ({total/1e9:.3f} GB)", flush=True)
    print(f"[sha] manifest -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("list").set_defaults(func=stage_list)
    p = sub.add_parser("download")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--symbols", default="")
    p.add_argument("--with-daily", action="store_true")
    p.add_argument("--daily-min-month", default="")
    p.add_argument("--daily-stop", type=int, default=8)
    p.set_defaults(func=stage_download)
    p = sub.add_parser("parse")
    p.add_argument("--start", default="2017-01-01")
    p.add_argument("--end", default="")
    p.add_argument("--symbols", default="")
    p.set_defaults(func=stage_parse)
    sub.add_parser("universe").set_defaults(func=stage_universe)
    sub.add_parser("sha").set_defaults(func=stage_sha)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
