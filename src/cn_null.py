"""Null distribution of the label-permutation RankIC (spec 9.5) plus a mechanism check."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cn_common as C
import cn_metrics as MT

MECH_FEATURES = ["STD20", "STD60", "ROC20", "MAX20", "BETA20", "VMA20"]


def load_label(eff):
    return pd.read_parquet(C.processed_dir(eff) / "label_raw.parquet")["LABEL0"]


def autocorr(x, lag):
    a = np.asarray(pd.Series(x).dropna().values, dtype=float)
    if len(a) <= lag + 5:
        return float("nan")
    return float(np.corrcoef(a[:-lag], a[lag:])[0, 1])


def run_rank_ic(run_dir, label, seg):
    pred = pd.read_parquet(run_dir / "predictions.parquet")["score"]
    lab = C.slice_segment(label.to_frame("label"), seg)["label"]
    _ic, ric = MT.daily_ic(pred, lab)
    return pred, ric


def shuffle_dirs(eff):
    root = C.results_root()
    pat = re.compile(r"^cn_%s_%s_shuffle[0-9]+_s[0-9]+_[0-9a-z]+$" % (eff["stage"], eff["preprocess"]))
    return sorted([d for d in root.iterdir() if d.is_dir() and pat.match(d.name)])


def real_dirs(eff, tier):
    root = C.results_root()
    pat = re.compile(r"^cn_%s_%s_s([0-9]+)_%s$" % (eff["stage"], eff["preprocess"], tier))
    return sorted([d for d in root.iterdir() if d.is_dir() and pat.match(d.name)])


def metrics_of(run_dir):
    return json.loads((run_dir / "metrics.json").read_text())


def exposures(pred, label, feats):
    out = {}
    base = pd.concat([pred.rename("pred"), label.rename("label")], axis=1, join="inner")
    for f in feats.columns:
        df = pd.concat([base, feats[f].rename("f")], axis=1, join="inner").dropna()
        s1, s2 = [], []
        for _dt, g in df.groupby(level="datetime"):
            if len(g) < 30:
                continue
            s1.append(g["pred"].corr(g["f"], method="spearman"))
            s2.append(g["f"].corr(g["label"], method="spearman"))
        s1, s2 = pd.Series(s1).dropna(), pd.Series(s2).dropna()
        out[f] = {
            "corr_pred_feat": float(s1.mean()),
            "corr_pred_feat_t": float(s1.mean() / s1.std() * np.sqrt(len(s1))),
            "feat_ic": float(s2.mean()),
            "feat_ic_t": float(s2.mean() / s2.std() * np.sqrt(len(s2))),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="full")
    ap.add_argument("--arm", default="default")
    ap.add_argument("--tier", default="1x")
    ap.add_argument("--mech-features", action="store_true")
    a = ap.parse_args(argv)

    eff = C.effective_config(C.load_config(), a.stage, a.arm)
    seg = eff["segments"]["test"]
    label = load_label(eff)

    rows = []
    for d in shuffle_dirs(eff):
        m = metrics_of(d)
        _pred, ric = run_rank_ic(d, label, seg)
        bs = m["bootstrap"]["rank_ic_mean"]
        rows.append({
            "run_id": d.name,
            "train_seed": m["run"]["seed"],
            "shuffle_seed": m["run"].get("shuffle_seed"),
            "rank_ic": float(m["prediction"]["RankIC"]),
            "ci95": bs["ci95"],
            "n_days": len(ric),
            "ric_std": float(ric.std()),
            "se_iid": float(ric.std() / np.sqrt(len(ric))),
            "acf1": autocorr(ric, 1),
            "acf5": autocorr(ric, 5),
        })

    reals = []
    for d in real_dirs(eff, a.tier):
        m = metrics_of(d)
        _pred, ric = run_rank_ic(d, label, seg)
        bs = m["bootstrap"]["rank_ic_mean"]
        reals.append({"run_id": d.name, "rank_ic": float(m["prediction"]["RankIC"]),
                      "ci95": bs["ci95"], "acf1": autocorr(ric, 1), "acf5": autocorr(ric, 5),
                      "se_iid": float(ric.std() / np.sqrt(len(ric)))})

    nv = np.array([r["rank_ic"] for r in rows], dtype=float)
    stats = {
        "n_runs": int(len(nv)),
        "mean": float(nv.mean()),
        "std": float(nv.std(ddof=1)) if len(nv) > 1 else 0.0,
        "min": float(nv.min()),
        "max": float(nv.max()),
        "p2_5": float(np.percentile(nv, 2.5)),
        "p97_5": float(np.percentile(nv, 97.5)),
        "median": float(np.median(nv)),
        "se_mean": float(nv.std(ddof=1) / np.sqrt(len(nv))),
    }
    real_mean = float(np.mean([r["rank_ic"] for r in reals]))
    real_std = float(np.std([r["rank_ic"] for r in reals], ddof=1)) if len(reals) > 1 else 0.0
    comp = {
        "real_mean": real_mean,
        "real_std": real_std,
        "real_n": len(reals),
        "null_mean": stats["mean"],
        "null_p97_5": stats["p97_5"],
        "real_minus_null_mean": real_mean - stats["mean"],
        "real_minus_null_p97_5": real_mean - stats["p97_5"],
        # scale must be the null distribution spread (std), not se_mean of the mean (understates spread by sqrt(24))
        "real_z_vs_null_dist": (real_mean - stats["mean"]) / stats["std"] if stats["std"] else float("nan"),
    }

    lines = ["| run | train_seed | shuffle_seed | RankIC | block-bootstrap 95% CI | SE_iid | ACF(lag1) | ACF(lag5) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s | %.5f | [%.5f, %.5f] | %.5f | %+.4f | %+.4f |"
                     % (r["run_id"], r["train_seed"], r["shuffle_seed"], r["rank_ic"],
                        r["ci95"][0], r["ci95"][1], r["se_iid"], r["acf1"], r["acf5"]))
    table = chr(10).join(lines)
    print(table)
    print()
    print("[null] n=%d mean=%.5f std=%.5f min=%.5f max=%.5f p2.5=%.5f p97.5=%.5f median=%.5f"
          % (stats["n_runs"], stats["mean"], stats["std"], stats["min"], stats["max"],
             stats["p2_5"], stats["p97_5"], stats["median"]))
    print("[real] n=%d mean=%.5f std=%.5f  (per-run: %s)"
          % (comp["real_n"], real_mean, real_std, [round(r["rank_ic"], 5) for r in reals]))
    print("[compare] real-null_mean=%+.5f  real-null_p97.5=%+.5f  z(vs null std)=%+.2f"
          % (comp["real_minus_null_mean"], comp["real_minus_null_p97_5"], comp["real_z_vs_null_dist"]))
    print("[acf] shuffle mean ACF1=%+.4f ACF5=%+.4f | real mean ACF1=%+.4f ACF5=%+.4f"
          % (np.mean([r["acf1"] for r in rows]), np.mean([r["acf5"] for r in rows]),
             np.mean([r["acf1"] for r in reals]), np.mean([r["acf5"] for r in reals])))

    mech = {}
    if a.mech_features:
        import pyarrow.parquet as pq
        fpath = C.processed_dir(eff) / "features.parquet"
        cols = [c for c in pq.read_schema(fpath).names if c in MECH_FEATURES]
        feats = pd.read_parquet(fpath, columns=cols)
        feats = C.slice_segment(feats, seg)
        picks = [rows[0]["run_id"], sorted(rows, key=lambda r: r["rank_ic"])[-1]["run_id"]]
        if reals:
            picks.append(reals[0]["run_id"])
        for rid in picks:
            pred = pd.read_parquet(C.results_root() / rid / "predictions.parquet")["score"]
            mech[rid] = exposures(pred, label, feats)
            print("[mech] %s" % rid)
            for f, v in mech[rid].items():
                print("   %-7s corr(pred,f)=%+.4f (t=%+.1f)   IC(f)=%+.4f (t=%+.1f)"
                      % (f, v["corr_pred_feat"], v["corr_pred_feat_t"], v["feat_ic"], v["feat_ic_t"]))

    out = {"stats": stats, "compare": comp, "runs": rows, "real": reals, "mechanism": mech,
           "table_md": table}
    (C.PROJECT_ROOT / "results" / "cn" / "null_distribution.json").write_text(json.dumps(out, indent=2))
    (C.PROJECT_ROOT / "results" / "cn" / "null_distribution.md").write_text(table + chr(10))
    print("[null] written results/cn/null_distribution.{json,md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
