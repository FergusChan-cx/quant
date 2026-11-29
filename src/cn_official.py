"""B3: run qlib's official LightGBM+Alpha158 workflow untouched except for provider_uri."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cn_common as C

OFFICIAL_REL = "examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml"
OUR_REL = "configs/cn/official_lightgbm_alpha158_cn.yaml"
QRUN = "/mnt/ssd1/chenxi/miniconda3/envs/qlib/bin/qrun"

# examples/benchmarks/README.md, "Results on CSI300 / Alpha158 dataset", LightGBM row
README = {
    "IC": 0.0448,
    "ICIR": 0.3660,
    "Rank IC": 0.0469,
    "Rank ICIR": 0.3877,
    "Annualized Return": 0.0901,
    "Information Ratio": 1.0164,
    "Max Drawdown": -0.1038,
}


def check_diff():
    src = C.VENDOR_PYQLIB / OFFICIAL_REL
    dst = C.PROJECT_ROOT / OUR_REL
    proc = subprocess.run(["diff", "-u", str(src), str(dst)], capture_output=True, text=True)
    diff = proc.stdout
    changed = [l for l in diff.splitlines()
               if (l.startswith("+") or l.startswith("-")) and not l.startswith(("+++", "---"))]
    print("[official] diff hunk (verbatim):")
    print(diff)
    print("[official] changed lines: %d" % len(changed))
    assert len(changed) == 2, "official yaml differs in more than one replaced line"
    assert all("provider_uri" in l for l in changed), "the only difference must be provider_uri"
    (C.PROJECT_ROOT / "docs").mkdir(parents=True, exist_ok=True)
    (C.PROJECT_ROOT / "docs" / "official_yaml.diff").write_text(diff)
    return diff


def run_workflow():
    """Execute the official yaml through qlib own workflow entry (what qrun does).

    The yaml stays byte-identical apart from provider_uri; only the mlflow recorder URI
    is supplied at runtime, because qlib 0.9.7 hard-codes "file:" + cwd + "/mlruns"
    which mlflow>=3 resolves as a relative path.
    """
    import qlib
    import yaml as pyyaml
    from qlib.model.trainer import task_train

    cfg = pyyaml.safe_load(open(C.PROJECT_ROOT / OUR_REL))
    qlib.init(**dict(cfg["qlib_init"]), exp_manager=C.exp_manager_config("workflow"))
    recorder = task_train(cfg["task"], experiment_name="workflow")
    recorder.save_objects(config=cfg)
    print("[official] recorder id: %s" % recorder.id, flush=True)
    return recorder.id


def _experiment_dir(name="workflow"):
    root = C.PROJECT_ROOT / "mlruns"
    for meta in sorted(root.glob("*/meta.yaml")):
        m = re.search("^name: (.+)$", meta.read_text(), flags=re.M)
        if m and m.group(1).strip() == name:
            return meta.parent
    raise AssertionError("experiment %r not found under %s" % (name, root))


def _latest_run(name="workflow"):
    exp = _experiment_dir(name)
    runs = [p for p in exp.iterdir() if (p / "meta.yaml").exists()]
    assert runs, "no run in experiment %s" % exp
    return max(runs, key=lambda p: (p / "meta.yaml").stat().st_mtime)


def _port_vals(port, key):
    sub = port.loc[key]
    if isinstance(sub, pd.DataFrame):
        sub = sub.iloc[:, 0]
    return {str(k).lower(): float(v) for k, v in sub.items()}


def collect():
    run_dir = _latest_run("workflow")
    print("[official] mlflow run dir: %s" % run_dir)
    metrics = {}
    mdir = run_dir / "metrics"
    if mdir.exists():
        for f in sorted(mdir.iterdir()):
            parts = f.read_text().split()
            if len(parts) >= 2:
                metrics[f.name] = float(parts[1])
    print("[official] logged metrics: %s" % json.dumps(metrics, indent=2))

    arts = run_dir / "artifacts"
    for nm in ("ic.pkl", "ric.pkl"):
        p = arts / "sig_analysis" / nm
        if p.exists():
            ser = pd.read_pickle(p)
            print("[official] %s: n=%d mean=%.6f std=%.6f" % (nm, len(ser), ser.mean(), ser.std()))
    port = None
    pa = arts / "portfolio_analysis" / "port_analysis_1day.pkl"
    if pa.exists():
        port = pd.read_pickle(pa)
        print("[official] port_analysis_1day.pkl:")
        print(port.to_string())

    ours = {}
    for k in ("IC", "ICIR", "Rank IC", "Rank ICIR"):
        if k in metrics:
            ours[k] = metrics[k]
    if port is not None:
        idx = list(port.index.get_level_values(0).unique())
        if "excess_return_without_cost" in idx:
            v = _port_vals(port, "excess_return_without_cost")
            ours["Annualized Return"] = v["annualized_return"]
            ours["Information Ratio"] = v["information_ratio"]
            ours["Max Drawdown"] = v["max_drawdown"]
        if "excess_return_with_cost" in idx:
            v = _port_vals(port, "excess_return_with_cost")
            ours["Annualized Return (with cost)"] = v["annualized_return"]
            ours["Information Ratio (with cost)"] = v["information_ratio"]
            ours["Max Drawdown (with cost)"] = v["max_drawdown"]
    print("[official] extracted values: %s" % json.dumps(ours, indent=2))

    rows = []
    for k, ref in README.items():
        val = ours.get(k, float("nan"))
        dev = (val - ref) / abs(ref) * 100.0 if ref else float("nan")
        rows.append((k, ref, val, dev, "YES" if abs(dev) <= 10.0 else "NO"))
    lines = ["| Metric | Official (README) | Ours (0.9.7 official yaml) | Deviation % | Within +-10% |",
             "|---|---|---|---|---|"]
    for k, ref, val, dev, ok in rows:
        lines.append("| %s | %.4f | %.4f | %+.2f%% | %s |" % (k, ref, val, dev, ok))
    table = chr(10).join(lines)
    print("[official] comparison table:")
    print(table)
    out = {"mlflow_run": str(run_dir), "logged_metrics": metrics, "ours": ours, "readme": README,
           "table_md": table,
           "rows": [{"metric": k, "official": ref, "ours": val, "deviation_pct": dev, "within_10pct": ok == "YES"}
                    for k, ref, val, dev, ok in rows]}
    (C.PROJECT_ROOT / "docs").mkdir(parents=True, exist_ok=True)
    (C.PROJECT_ROOT / "docs" / "_official_table.md").write_text(table + chr(10))
    (C.PROJECT_ROOT / "results" / "cn").mkdir(parents=True, exist_ok=True)
    (C.PROJECT_ROOT / "results" / "cn" / "official_repro.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        check_diff()
    if a.run:
        check_diff()
        run_workflow()
    if a.collect:
        collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
