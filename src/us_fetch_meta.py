#!/usr/bin/env python
"""Fetch S&P 500 constituents (qlib official us_index collector) + historical membership meta."""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import requests
import requests as _rq

_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36 qlib-us-collector"
)
_orig_get = _rq.get


def _get_with_ua(url, **kwargs):
    headers = kwargs.pop("headers", None) or {}
    headers.setdefault("User-Agent", _UA)
    return _orig_get(url, headers=headers, **kwargs)


_rq.get = _get_with_ua

V = Path("/mnt/storage/chenxi/quant/vendor/pyqlib_us")
P = Path("/mnt/storage/chenxi/quant/project")
sys.path.insert(0, str(V))
sys.path.insert(0, str(V / "scripts"))

from data_collector.us_index.collector import SP500Index

META = P / "data/us/meta"
META.mkdir(parents=True, exist_ok=True)
TODAY = datetime.date.today().isoformat()
facts = {"fetch_date": TODAY}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ---------- 1. current constituents via official qlib collector ----------
idx = SP500Index(index_name="SP500", qlib_dir=str(P / "data/us/qlib_bin"))
source_url = idx._target_url
facts["constituents_source_url"] = source_url

resp = idx._request_new_companies()
facts["constituents_http_status"] = resp.status_code
tables = pd.read_html(resp.text)

main = None
for t in tables:
    cols = [str(c) for c in getattr(t, "columns", [])]
    if "Symbol" in cols and len(t) >= 400:
        main = t
        break
if main is None:
    raise SystemExit("ERROR: could not locate constituents table on wikipedia page")

sym_df = idx.filter_df(main)
symbols = [str(s).strip() for s in sym_df.iloc[:, 0].tolist() if str(s).strip()]
facts["constituents_count_official_filter"] = len(symbols)
facts["constituents_unique"] = len(set(symbols))

keep = [c for c in ["Symbol", "Security", "GICS Sector", "GICS Sub-Industry", "Date added", "CIK", "Founded"] if c in main.columns]
const = main.loc[:, keep].copy()
const["Symbol"] = const["Symbol"].astype(str).str.strip()
const = const[const["Symbol"].isin(symbols)].drop_duplicates("Symbol").sort_values("Symbol").reset_index(drop=True)
const["source_url"] = source_url
const["fetch_date"] = TODAY
const_path = META / f"sp500_constituents_{TODAY}.csv"
const.to_csv(const_path, index=False)
facts["constituents_saved"] = str(const_path)
facts["constituents_rows"] = int(len(const))
facts["constituents_sha256"] = sha256(const_path)
facts["constituents_with_date_added"] = int(const["Date added"].notna().sum()) if "Date added" in const else 0

# yahoo-native symbols for the downloader (Yahoo uses BRK-B, not BRK.B)
yahoo_symbols = [s.replace(".", "-") for s in symbols]
bench = ["^GSPC", "^NDX", "^DJI"]
sym_file = META / "sp500_symbols.txt"
sym_file.write_text("\n".join(yahoo_symbols + bench) + "\n")
facts["symbol_file"] = str(sym_file)
facts["symbols_for_download"] = len(yahoo_symbols) + len(bench)
facts["bench_symbols"] = bench
dot_symbols = [s for s in symbols if "." in s]
facts["symbols_with_dot_remapped"] = dot_symbols

# cross-check vs fja05680 current list
try:
    x = pd.read_csv("/tmp/dl_sp500.csv")
    xset = set(x["Symbol"].astype(str).str.strip())
    facts["crosscheck_fja05680_rows"] = int(len(x))
    facts["crosscheck_only_wiki"] = sorted(set(symbols) - xset)
    facts["crosscheck_only_fja"] = sorted(xset - set(symbols))
except Exception as e:  # noqa: BLE001
    facts["crosscheck_error"] = repr(e)

# ---------- 2. historical membership (PIT) meta ----------
HIST_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"
BRIEF_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/SP500.csv"
facts["history_url_requested_by_brief"] = BRIEF_URL
facts["history_url_actually_used"] = HIST_URL
try:
    r = requests.get(BRIEF_URL, timeout=30)
    facts["brief_url_http_status"] = r.status_code
except Exception as e:  # noqa: BLE001
    facts["brief_url_http_status"] = repr(e)

r = requests.get(HIST_URL, timeout=60)
r.raise_for_status()
hist_path = META / "SP500_history.csv"
hist_path.write_bytes(r.content)
hist = pd.read_csv(hist_path)
facts["history_rows"] = int(len(hist))
facts["history_columns"] = list(hist.columns)
facts["history_sha256"] = sha256(hist_path)
if "start_date" in hist:
    facts["history_start_min"] = str(pd.to_datetime(hist["start_date"]).min().date())
if "end_date" in hist:
    facts["history_end_max"] = str(pd.to_datetime(hist["end_date"]).max().date())
    facts["history_still_active"] = int(hist["end_date"].isna().sum())

(META / "sources.json").write_text(json.dumps(facts, indent=2, default=str))
print(json.dumps(facts, indent=2, default=str))
