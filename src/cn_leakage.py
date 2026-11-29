"""B7: leakage-check evidence generator for the A-share baseline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cn_common as C


def check_features_no_lookahead():
    """Recompute Alpha158 features with two different end dates and compare the overlap."""
    from qlib.contrib.data.loader import Alpha158DL
    from qlib.data import D

    conf = {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}}
    fields, names = Alpha158DL.get_feature_config(conf)
    insts = ["SH600000", "SZ000001", "SH600519", "SZ000002", "SH601318"]
    a = D.features(insts, fields, start_time="2019-01-02", end_time="2019-06-28", freq="day", disk_cache=0)
    b = D.features(insts, fields, start_time="2019-01-02", end_time="2020-12-31", freq="day", disk_cache=0)
    common = a.index.intersection(b.index)
    da, db = a.loc[common], b.loc[common]
    same = bool(np.allclose(da.values, db.values, equal_nan=True, rtol=0, atol=1e-10))
    out = {
        "n_instruments": len(insts),
        "n_features": len(fields),
        "n_common_days": int(len(common)),
        "max_abs_diff": float(np.nanmax(np.abs(da.values - db.values))),
        "nan_pattern_mismatch": int((da.isna() != db.isna()).values.sum()),
        "identical_when_end_date_moves": same,
    }
    print("[leak-1] " + json.dumps(out, indent=2))
    assert same, "Alpha158 features changed when the end date moved -> forward-looking information"
    return out


def check_pit_universe():
    p = C.PROJECT_ROOT / "data" / "cn" / "qlib_bin" / "instruments" / "csi300.txt"
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    codes = sorted({l.split()[0] for l in lines})
    from qlib.data import D

    def members(day):
        return set(D.list_instruments(D.instruments(market="csi300"), start_time=day, end_time=day, as_list=True))

    a, b = members("2015-01-05"), members("2025-01-02")
    out = {
        "file": str(p),
        "file_lines": len(lines),
        "distinct_codes": len(codes),
        "has_start_end_dates_per_line": len(lines[0].split()) == 3,
        "sample_lines": lines[:2] + lines[-2:],
        "members_2015_01_05": len(a),
        "members_2025_01_02": len(b),
        "only_in_2015": len(a - b),
        "only_in_2025": len(b - a),
    }
    print("[leak-3] " + json.dumps(out, indent=2))
    assert out["has_start_end_dates_per_line"], "csi300.txt is not a point-in-time segment file"
    assert len(a) > 0 and len(b) > 0 and (a - b), "universe does not change over time: PIT unproven"
    return out


def check_test_segment_isolation():
    """Show, by line number, that the test segment is only touched at evaluation time."""
    hits = []
    for rel in ("src/cn_run.py", "src/cn_model.py"):
        for i, line in enumerate((C.PROJECT_ROOT / rel).read_text().splitlines(), start=1):
            if '"test"' in line or "segments.test" in line or "segs[\"test\"]" in line:
                hits.append("%s:%d: %s" % (rel, i, line.strip()))
    print("[leak-4] test-segment code sites:")
    for h in hits:
        print("   " + h)
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke")
    a = ap.parse_args(argv)
    eff = C.effective_config(C.load_config(), a.stage)
    C.init_qlib(eff)
    meta = json.loads((C.processed_dir(eff) / "meta.json").read_text())
    out = {
        "fit_window_audit": meta.get("fit_audit"),
        "features_no_lookahead": check_features_no_lookahead(),
        "pit_universe": check_pit_universe(),
        "test_segment_code_sites": check_test_segment_isolation(),
    }
    (C.PROJECT_ROOT / "docs").mkdir(parents=True, exist_ok=True)
    (C.PROJECT_ROOT / "docs" / "_leakage_raw.json").write_text(json.dumps(out, indent=2, default=str))
    print("[leak] written docs/_leakage_raw.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
