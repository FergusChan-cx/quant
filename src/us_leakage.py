"""Leakage-check evidence generator for the US baseline (spec §9, five items).

Writes machine-readable evidence to results/us/_leakage_raw_us.json; the prose version
lives in docs/leakage_checks_us.md. Item 3 (point-in-time universe) does NOT pass for the
US data and this script reports that honestly instead of dressing it up.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import us_common as C

RAW_OUT = C.results_root() / "_leakage_raw_us.json"
TICKERS = ["AAPL", "MSFT", "XOM", "JPM", "JNJ"]


def check_features_no_lookahead():
    """Recompute the 158 Alpha158 features with two different end dates and compare."""
    from qlib.data import D

    import us_handler

    fields, names = us_handler.feature_config()
    a = D.features(TICKERS, fields, start_time="2019-01-02", end_time="2019-06-28", freq="day", disk_cache=0)
    b = D.features(TICKERS, fields, start_time="2019-01-02", end_time="2020-12-31", freq="day", disk_cache=0)
    common = a.index.intersection(b.index)
    da, db = a.loc[common], b.loc[common]
    same = bool(np.allclose(da.values, db.values, equal_nan=True, rtol=0, atol=1e-10))
    out = {
        "n_instruments": len(TICKERS), "instruments": TICKERS,
        "n_features": len(fields), "n_common_days": int(common.get_level_values("datetime").nunique()),
        "n_common_rows": int(len(common)),
        "max_abs_diff": float(np.nanmax(np.abs(da.values - db.values))),
        "nan_pattern_mismatch": int((da.isna() != db.isna()).values.sum()),
        "identical_when_end_date_moves": same,
        "vwap_note": "the only substituted expression is VWAP0 = ($high+$low+$close)/3/$close, "
                     "a per-row expression with no window of its own",
    }
    print("[leak-1] " + json.dumps(out, indent=2))
    assert same, "Alpha158 features changed when the end date moved -> forward-looking information"
    return out


def check_preprocess(eff):
    """Item 2: under the MAIN arm (Alpha158 defaults) there is nothing fitted on features."""
    meta = json.loads((C.processed_dir(eff) / "meta.json").read_text())
    fa = meta.get("fit_audit", {})
    out = {
        "arm": fa.get("arm"),
        "infer_processors": fa.get("infer_processors"),
        "learn_processors": fa.get("learn_processors"),
        "processors_holding_a_fit_window": fa.get("fitted_processors_with_fit_window"),
        "cszscore_rebuild_max_abs_diff": fa.get("cszscore_rebuild_max_abs_diff"),
        "csz_daily_mean_abs": fa.get("daily_mean_abs"),
        "csz_daily_std": fa.get("daily_std"),
        "meta_file": str(C.processed_dir(eff) / "meta.json"),
        "handler_kwargs": meta.get("handler_kwargs"),
    }
    print("[leak-2] " + json.dumps(out, indent=2))
    assert out["arm"] == "default" and out["infer_processors"] == [], "main arm is not the Alpha158 default"
    assert out["processors_holding_a_fit_window"] == [], "a processor holds a fit window in the main arm"
    return out


def check_universe(market="sp500"):
    """Item 3: is the universe point-in-time? For this US dataset it is NOT."""
    from qlib.data import D

    p = C.instruments_path(market)
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    codes = sorted({l.split()[0] for l in lines})
    meta = json.loads((C.PROJECT_ROOT / "data/us/meta/sp500_universe.json").read_text())

    def members(day):
        return set(D.list_instruments(D.instruments(market=market), start_time=day, end_time=day, as_list=True))

    a, b = members("2015-01-05"), members("2025-01-02")
    late = [l.split()[0] for l in lines if l.split()[1] > "2020-12-31"]
    out = {
        "file": str(p),
        "file_lines": len(lines),
        "distinct_codes": len(codes),
        "lines_starting_with_caret": sum(1 for c in codes if c.startswith("^")),
        "has_start_end_dates_per_line": len(lines[0].split()) == 3,
        "sample_lines": lines[:2] + lines[-2:],
        "members_2015_01_05": len(a), "members_2025_01_02": len(b),
        "only_in_2015": len(a - b), "only_in_2025": len(b - a),
        "codes_with_first_data_after_2020_12_31": len(late),
        "excluded_indices": meta.get("excluded_indices"),
        "pit": False,
        "pit_verdict": "NOT point-in-time: the list is the CURRENT S&P 500 membership "
                       "(503 names, fetched 2026-11-02). Delisted / removed constituents are "
                       "absent, so every historical slice is survivorship-biased upward. "
                       "data/us/meta/SP500_history.csv (1262 rows, 1996-2026) exists for a future "
                       "PIT run but is NOT used in this phase (spec decision).",
    }
    print("[leak-3] " + json.dumps(out, indent=2))
    assert out["lines_starting_with_caret"] == 0, "index benchmarks leaked into the instrument list"
    return out


def check_test_segment_isolation():
    """Item 4: list, by line number, every place the test segment is touched."""
    hits = []
    for rel in ("src/us_run.py", "src/cn_model.py"):
        for i, line in enumerate((C.PROJECT_ROOT / rel).read_text().splitlines(), start=1):
            if '"test"' in line or "segments.test" in line or 'segs["test"]' in line:
                hits.append("%s:%d: %s" % (rel, i, line.strip()))
    print("[leak-4] test-segment code sites:")
    for h in hits:
        print("   " + h)
    return hits


def check_shuffle(stage="full", tier="1x", pattern="us_%s_default_shuffle*_s0_%s"):
    """Item 5: labels permuted within each date -> RankIC must collapse towards 0."""
    runs = []
    for d in sorted(C.results_root().glob(pattern % (stage, tier))):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        runs.append({"run_id": m["run"]["run_id"],
                     "shuffle_seed": m["run"].get("shuffle_seed"),
                     "RankIC": m["prediction"]["RankIC"], "IC": m["prediction"]["IC"],
                     "n_days": m["prediction"]["n_days"]})
    real = []
    for d in sorted(C.results_root().glob(("us_%s_default_s*_%s") % (stage, tier))):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        if m["run"].get("shuffle_label"):
            continue
        real.append(m["prediction"]["RankIC"])
    out = {"shuffle_runs": runs,
           "n_shuffle_seeds": len(runs),
           "shuffle_rank_ic_values": [r["RankIC"] for r in runs],
           "shuffle_rank_ic_mean": (float(np.mean([r["RankIC"] for r in runs])) if runs else None),
           "real_rank_ic_mean": (float(np.mean(real)) if real else None)}
    print("[leak-5] " + json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="full")
    ap.add_argument("--market", default="sp500")
    a = ap.parse_args(argv)
    eff = C.effective_config(C.load_config(), a.stage, market=a.market)
    C.init_qlib(eff)
    out = {
        "stage": a.stage,
        "market": a.market,
        "segments": eff["segments"],
        "benchmark": eff["backtest"]["benchmark"],
        "features_no_lookahead": check_features_no_lookahead(),
        "preprocess_main_arm": check_preprocess(eff),
        "universe_pit": check_universe(a.market),
        "test_segment_code_sites": check_test_segment_isolation(),
        "shuffled_label": check_shuffle(a.stage),
    }
    C.results_root().mkdir(parents=True, exist_ok=True)
    RAW_OUT.write_text(json.dumps(out, indent=2, default=str))
    print("[leak] written " + str(RAW_OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
