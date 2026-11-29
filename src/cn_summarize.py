"""Aggregate mean +- std across seeds for the preprocess ablation arms."""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cn_common as C

FIELDS = [
    ("IC", lambda m: m["prediction"]["IC"]),
    ("RankIC", lambda m: m["prediction"]["RankIC"]),
    ("ICIR", lambda m: m["prediction"]["ICIR"]),
    ("RankICIR", lambda m: m["prediction"]["RankICIR"]),
    ("excess_AR_gross", lambda m: m["backtest"]["gross"]["excess_vs_benchmark"]["annualized_return"]),
    ("excess_IR_gross", lambda m: m["backtest"]["gross"]["excess_vs_benchmark"]["information_ratio"]),
    ("excess_MDD_gross", lambda m: m["backtest"]["gross"]["excess_vs_benchmark"]["max_drawdown"]),
    ("excess_AR_net", lambda m: m["backtest"]["net"]["excess_vs_benchmark"]["annualized_return"]),
    ("excess_IR_net", lambda m: m["backtest"]["net"]["excess_vs_benchmark"]["information_ratio"]),
    ("excess_MDD_net", lambda m: m["backtest"]["net"]["excess_vs_benchmark"]["max_drawdown"]),
    ("turnover_mean", lambda m: m["backtest"]["turnover_mean"]),
]


def collect(arm, stage="full"):
    """tier -> list of metrics dicts (one per seed)."""
    root = C.results_root()
    out = {}
    for d in sorted(root.iterdir()):
        f = d / "metrics.json"
        if not d.is_dir() or not f.exists():
            continue
        m = json.loads(f.read_text())
        r = m.get("run", {})
        if r.get("stage", stage) != stage or r.get("shuffle_label"):
            continue
        if r.get("arm", "robustz") != arm:
            continue
        out.setdefault(r["cost_tier"], []).append(m)
    return out


def ms(values):
    if len(values) == 1:
        return "%.4f (n=1)" % values[0]
    return "%.4f +- %.4f" % (st.mean(values), st.stdev(values))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="full")
    ap.add_argument("--arms", default="default,robustz")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    arms = a.arms.split(",")
    header = ["arm", "tier", "n_seeds"] + [name for name, _ in FIELDS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    data = {}
    for arm in arms:
        per_tier = collect(arm, a.stage)
        data[arm] = {}
        for tier in sorted(per_tier):
            runs = per_tier[tier]
            row = [arm, tier, str(len(runs))]
            data[arm][tier] = {"n_seeds": len(runs)}
            for name, fn in FIELDS:
                vals = [float(fn(m)) for m in runs]
                data[arm][tier][name] = {"mean": st.mean(vals),
                                         "std": st.stdev(vals) if len(vals) > 1 else 0.0,
                                         "values": vals}
                row.append(ms(vals))
            lines.append("| " + " | ".join(row) + " |")
    table = chr(10).join(lines)
    print(table)
    out = Path(a.out) if a.out else (C.PROJECT_ROOT / "results" / "cn" / ("summary_%s.md" % a.stage))
    out.write_text(table + chr(10))
    (C.PROJECT_ROOT / "results" / "cn" / ("summary_%s.json" % a.stage)).write_text(json.dumps(data, indent=2))
    print(chr(10) + "[summarize] written " + str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
