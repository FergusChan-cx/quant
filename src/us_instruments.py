"""Build the qlib instrument files for the US baseline (Step 1 Phase E).

Input : data/us/qlib_bin/instruments/all.txt  (506 lines = 503 constituents + 3 indices)
Output: data/us/qlib_bin/instruments/sp500.txt    503 current constituents, index
                                                   benchmarks ^GSPC/^NDX/^DJI excluded
        data/us/qlib_bin/instruments/sp500c50.txt 464 names (E4 arm: the 39 names whose
                                                   calendar coverage is < 50% removed)
        data/us/meta/sp500_universe.json          counts + the excluded name list

Every line keeps the instrument's real first/last data day as its [start, end], so qlib
never requests a bar that does not exist.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import us_common as C

INDEX_CODES = {"^GSPC", "^NDX", "^DJI"}
COVERAGE_MIN = 0.50


def read_all():
    """[(code, start, end)] from instruments/all.txt, order preserved."""
    p = C.PROJECT_ROOT / "data" / "us" / "qlib_bin" / "instruments" / "all.txt"
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        code, start, end = line.split()
        out.append((code, start, end))
    return out


def n_bars(code):
    """Count finite positive closes, excluding Qlib calendar padding.

    qlib bin feature dirs are lowercase (features/aapl/...) while all.txt keeps the
    exchange-style case (AAPL); qlib lowercases internally, so this must too.
    """
    f = C.PROJECT_ROOT / "data" / "us" / "qlib_bin" / "features" / code.lower() / "close.day.bin"
    if not f.exists():
        return 0
    arr = np.fromfile(f, dtype="<f4")
    return int((np.isfinite(arr[1:]) & (arr[1:] > 0)).sum())


def calendar_len():
    return len([l for l in (C.PROJECT_ROOT / "data/us/qlib_bin/calendars/day.txt").read_text().splitlines()
                if l.strip()])


def build(write=True):
    rows = read_all()
    codes = [r[0] for r in rows]
    idx = [c for c in codes if c in INDEX_CODES or c.startswith("^")]
    keep = [r for r in rows if not r[0].startswith("^")]
    cal = calendar_len()
    cov = {r[0]: n_bars(r[0]) / cal for r in keep}
    low = [r for r in keep if cov[r[0]] < COVERAGE_MIN]
    high = [r for r in keep if cov[r[0]] >= COVERAGE_MIN]

    def fmt(rs):
        return "".join("%s\t%s\t%s\n" % r for r in rs)

    outs = {}
    if write:
        d = C.PROJECT_ROOT / "data" / "us" / "qlib_bin" / "instruments"
        (d / "sp500.txt").write_text(fmt(keep))
        (d / "sp500c50.txt").write_text(fmt(high))
        meta = C.PROJECT_ROOT / "data" / "us" / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        info = {
            "source": "data/us/qlib_bin/instruments/all.txt (current S&P 500 constituents, "
                      "fetched 2026-11-02 from Wikipedia via qlib's us_index collector)",
            "calendar_days": cal,
            "all_txt_lines": len(rows),
            "excluded_indices": idx,
            "sp500_count": len(keep),
            "sp500c50_count": len(high),
            "coverage_threshold": COVERAGE_MIN,
            "excluded_low_coverage": [{"code": r[0], "start": r[1], "end": r[2],
                                       "coverage": round(cov[r[0]], 4)} for r in low],
            "pit": False,
            "pit_note": "current-constituent reconstruction: survivorship bias, "
                        "see data_report_us.md §6",
        }
        (meta / "sp500_universe.json").write_text(json.dumps(info, indent=2))
        outs = info
    print(json.dumps({"all_txt": len(rows), "indices_excluded": idx,
                      "sp500": len(keep), "sp500c50": len(high),
                      "low_coverage_codes": [r[0] for r in low],
                      "calendar_days": cal}, indent=2))
    return outs or {"sp500": len(keep), "sp500c50": len(high), "low_coverage": [r[0] for r in low]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    build(write=not a.no_write)
    return 0


if __name__ == "__main__":
    sys.exit(main())
