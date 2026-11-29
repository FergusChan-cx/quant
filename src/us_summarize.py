"""Aggregate the US runs: mean +- std across seeds, per universe / tag / cost tier."""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import us_common as C

NL = chr(10)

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

CAPTION = (
    "口径：Alpha158（UsAlpha158，仅 VWAP0 用典型价 (H+L+C)/3 代理），LGBM 超参与 A 股完全相同"
    "（configs/cn/baseline_cn.yaml 原值，未再调参），"
    "train 2010-01-01~2018-12-31 / valid 2019-01-01~2020-12-31 / test 2021-01-01~2026-10-30，"
    "benchmark ^gspc，Topk50/Drop5，**无涨跌停限制**（limit_threshold=None），年化 = 252 交易日。"
    "tag 说明：'-' = 主口径 503 只；'c50' = 排除 39 只低覆盖率标的后的 464 只（E4 敏感性）；"
    "'shuffle' = 打乱标签（防泄露对照，n=1）。成本档：1x = 单边 5bp，2x = 单边 10bp。"
    "gross = 扣费前，net = 扣费后；excess_* = 相对 ^gspc 的超额（qlib risk_analysis 口径，N=252）。"
)


def collect(stage="full", arm=None):
    """(universe, tag) -> tier -> list of metrics dicts (one per seed)."""
    root = C.results_root()
    out = {}
    for d in sorted(root.iterdir()):
        f = d / "metrics.json"
        if not d.is_dir() or not f.exists():
            continue
        m = json.loads(f.read_text())
        r = m.get("run", {})
        if r.get("stage", stage) != stage:
            continue
        if arm and r.get("arm", "default") != arm:
            continue
        rid = r["run_id"]
        tag = r.get("tag") or ""
        if not tag:
            for t in ("c50", "robustz", "shuffle"):
                if "_%s" % t in rid:
                    tag = t
                    break
        out.setdefault((r.get("universe", "?"), tag), {}).setdefault(r["cost_tier"], []).append(m)
    return out


def ms(values, fmt="%.4f"):
    if len(values) == 1:
        return (fmt % values[0]) + " (n=1)"
    return (fmt + " +- " + fmt) % (st.mean(values), st.stdev(values))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="full")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    data = collect(a.stage)
    header = ["universe", "tag", "tier", "n_seeds"] + [n for n, _ in FIELDS] + ["RankIC_95CI", "SharpeNet_95CI"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    blob = {}
    for (uni, tag) in sorted(data):
        for tier in sorted(data[(uni, tag)]):
            runs = data[(uni, tag)][tier]
            key = "%s|%s|%s" % (uni, tag or "-", tier)
            row = [uni, tag or "-", tier, str(len(runs))]
            blob[key] = {"n_seeds": len(runs)}
            for name, fn in FIELDS:
                vals = [float(fn(m)) for m in runs]
                blob[key][name] = {"mean": st.mean(vals),
                                   "std": st.stdev(vals) if len(vals) > 1 else 0.0, "values": vals}
                row.append(ms(vals))
            lo = [m["bootstrap"]["rank_ic_mean"]["ci95"][0] for m in runs]
            hi = [m["bootstrap"]["rank_ic_mean"]["ci95"][1] for m in runs]
            row.append("[%.4f, %.4f]" % (st.mean(lo), st.mean(hi)))
            slo = [m["bootstrap"]["sharpe_net_after_cost"]["ci95"][0] for m in runs]
            shi = [m["bootstrap"]["sharpe_net_after_cost"]["ci95"][1] for m in runs]
            row.append("[%.3f, %.3f]" % (st.mean(slo), st.mean(shi)))
            blob[key]["RankIC_95CI"] = [st.mean(lo), st.mean(hi)]
            blob[key]["SharpeNet_95CI"] = [st.mean(slo), st.mean(shi)]
            lines.append("| " + " | ".join(row) + " |")
    table = NL.join(lines)

    per_run = ["## Per-run block-bootstrap 95% CI (block=21, 1000 resamples)", "",
               "| run_id | RankIC | RankIC 95% CI | net Sharpe | net Sharpe 95% CI |", "|---|---|---|---|---|"]
    for d in sorted(C.results_root().iterdir()):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        if m.get("run", {}).get("stage") != a.stage:
            continue
        b = m["bootstrap"]
        per_run.append("| %s | %.4f | [%.4f, %.4f] | %.3f | [%.3f, %.3f] |" % (
            m["run"]["run_id"], m["prediction"]["RankIC"],
            b["rank_ic_mean"]["ci95"][0], b["rank_ic_mean"]["ci95"][1],
            b["sharpe_net_after_cost"]["point_estimate"],
            b["sharpe_net_after_cost"]["ci95"][0], b["sharpe_net_after_cost"]["ci95"][1]))

    text = (("# 美股 baseline 汇总（stage=%s）" % a.stage) + NL + NL + CAPTION + NL + NL
            + "## 5 种子 x 2 成本档 均值 +- 标准差" + NL + NL + table + NL + NL + NL.join(per_run) + NL)
    print(table)
    out = Path(a.out) if a.out else (C.results_root() / ("summary_%s.md" % a.stage))
    out.write_text(text)
    (C.results_root() / ("summary_%s.json" % a.stage)).write_text(json.dumps(blob, indent=2))
    print(NL + "[summarize] written " + str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
