#!/usr/bin/env python
"""US daily market data: official qlib Yahoo collector -> normalize -> dump_bin (Phase C)."""
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

V = Path("/mnt/storage/chenxi/quant/vendor/pyqlib_us")
P = Path("/mnt/storage/chenxi/quant/project")
# NOTE: the vendor clone has no compiled C extensions, so qlib must resolve to the
# pip-installed pyqlib 0.9.7 in site-packages; only vendor/scripts goes on the path.
sys.path.insert(0, str(V / "scripts"))

from data_collector.base import Normalize
from data_collector.yahoo.collector import YahooCollectorUS1d, YahooNormalizeUS1d
from dump_bin import DumpDataAll

BASE = P / "data/us"
SRC = BASE / "source/yahoo_csv"
NORM = BASE / "source/yahoo_normalize"
BIN = BASE / "qlib_bin"
META = BASE / "meta"
for d in (SRC, NORM, BIN, META):
    d.mkdir(parents=True, exist_ok=True)

START = sys.argv[1] if len(sys.argv) > 1 else "2005-01-01"
STAGE = sys.argv[2] if len(sys.argv) > 2 else "all"  # all | dump_only
SYMBOLS = [s.strip() for s in (META / "sp500_symbols.txt").read_text().splitlines() if s.strip()]
DELAY = 0.6
WORKERS = 2


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class USCollector(YahooCollectorUS1d):
    def get_instrument_list(self):
        log(f"instrument list: {len(SYMBOLS)} symbols")
        return list(SYMBOLS)

    def _collector(self, instrument_list):
        errors = super()._collector(instrument_list)
        (META / "fetch_errors.txt").write_text("\n".join(errors) + "\n" if errors else "")
        return errors


def do_dump():
    log("STAGE dump_all")
    # NOTE: dump_bin runs on __call__, not in the constructor
    DumpDataAll(
        data_path=str(NORM),
        qlib_dir=str(BIN),
        include_fields="open,close,high,low,volume,factor",
        max_workers=8,
    ).dump()
    log("STAGE dump_all done")


def main():
    t0 = time.time()
    if STAGE == "dump_only":
        do_dump()
        return
    log(f"STAGE download start={START} symbols={len(SYMBOLS)} delay={DELAY}s workers={WORKERS}")
    USCollector(
        save_dir=str(SRC),
        start=START,
        interval="1d",
        max_workers=WORKERS,
        max_collector_count=1,
        delay=DELAY,
    ).collector_data()
    log(f"STAGE download done in {time.time()-t0:.0f}s; csv files={len(list(SRC.glob('*.csv')))}")

    log("STAGE normalize")
    Normalize(
        source_dir=SRC,
        target_dir=NORM,
        normalize_class=YahooNormalizeUS1d,
        max_workers=8,
        date_field_name="date",
        symbol_field_name="symbol",
    ).normalize()
    log(f"STAGE normalize done; files={len(list(NORM.glob('*.csv')))}")

    do_dump()

    stats = {
        "start_requested": START,
        "run_finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 1),
        "symbols_requested": len(SYMBOLS),
        "raw_csv_files": len(list(SRC.glob("*.csv"))),
        "normalize_csv_files": len(list(NORM.glob("*.csv"))),
        "feature_dirs": len(list((BIN / "features").glob("*"))) if (BIN / "features").exists() else 0,
        "fetch_errors": [x for x in (META / "fetch_errors.txt").read_text().splitlines() if x.strip()],
    }
    (META / "fetch_stats.json").write_text(json.dumps(stats, indent=2))
    log("STATS " + json.dumps(stats))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
