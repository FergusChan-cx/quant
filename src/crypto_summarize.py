"""Aggregate the crypto runs: mean +- std across seeds, per arm / tag / cost tier."""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import crypto_common as C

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
    ("net_AR", lambda m: m["backtest"]["net"]["risk"]["annualized_return"]),
    ("bench_AR", lambda m: m["backtest"]["benchmark_risk"]["annualized_return"]),
    ("turnover_mean", lambda m: m["backtest"]["turnover_mean"]),
]

CAPTION = (
    "口径：qlib 原生 Alpha158（158 特征，VWAP0 用 Binance 真实 vwap = quote_volume/volume），"
    "infer_processors=[]（真默认，不做特征标准化），learn_processors=[DropnaLabel, CSZScoreNorm(label)]；"
    "LGBM 超参与 A 股 configs/cn/baseline_cn.yaml 完全相同（未再调参）；"
    "train 2019-01-01~2022-12-31 / valid 2023-01-01~2023-12-31 / test 2024-01-01~2026-11-01；"
    "Topk10 / Drop2；**无涨跌停**（limit_threshold=None，trade_unit=1）；"
    "benchmark = **池内等权组合**（每日等权持有当月池内全部标的、零成本，close-to-close 实现收益）；"
    "年化按 365 天（加密 24/7），风险口径 = qlib risk_analysis 的 sum 累积式（AR=mean*365, IR=mean/std*sqrt(365)）。"
    "gross = 扣费前，net = 扣费后；excess_* = 相对池内等权的超额。"
    "**主口径 = clean**（剔除稳定币 + 25 个杠杆代币 BLVT，代码复用已按段拆分）；"
    "**敏感性 = levkept_sensitivity**（规格字面口径：只剔稳定币、保留杠杆代币），1 种子 × 1x。"
)


def collect(stage="full"):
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
        tag = r.get("tag") or ""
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
    header = ["arm", "tag", "tier", "n_seeds"] + [n for n, _ in FIELDS] + ["RankIC_95CI", "SharpeNet_95CI"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    blob = {}
    for (arm, tag) in sorted(data):
        for tier in sorted(data[(arm, tag)]):
            runs = data[(arm, tag)][tier]
            key = "%s|%s|%s" % (arm, tag or "-", tier)
            row = [arm, tag or "-", tier, str(len(runs))]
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
               "| run_id | RankIC | RankIC 95% CI | net Sharpe | net Sharpe 95% CI | net AR | excess_AR_net |",
               "|---|---|---|---|---|---|---|"]
    shuf = []
    for d in sorted(C.results_root().iterdir()):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        if m.get("run", {}).get("stage") != a.stage:
            continue
        b = m["bootstrap"]
        if m["run"].get("shuffle_label"):
            shuf.append(m)
            continue
        per_run.append("| %s | %.4f | [%.4f, %.4f] | %.3f | [%.3f, %.3f] | %.4f | %.4f |" % (
            m["run"]["run_id"], m["prediction"]["RankIC"],
            b["rank_ic_mean"]["ci95"][0], b["rank_ic_mean"]["ci95"][1],
            b["sharpe_net_after_cost"]["point_estimate"],
            b["sharpe_net_after_cost"]["ci95"][0], b["sharpe_net_after_cost"]["ci95"][1],
            m["backtest"]["net"]["risk"]["annualized_return"],
            m["backtest"]["net"]["excess_vs_benchmark"]["annualized_return"]))

    shuf_block = ["## 打乱标签对照（防泄露第 5 项）", "",
                  "| run_id | shuffle_seed | RankIC | IC | 扣费后超额年化 | net AR |",
                  "|---|---|---|---|---|---|"]
    for m in shuf:
        shuf_block.append("| %s | %s | %.4f | %.4f | %.4f | %.4f |" % (
            m["run"]["run_id"], m["run"].get("shuffle_seed"), m["prediction"]["RankIC"],
            m["prediction"]["IC"],
            m["backtest"]["net"]["excess_vs_benchmark"]["annualized_return"],
            m["backtest"]["net"]["risk"]["annualized_return"]))
    if shuf:
        real = [m["prediction"]["RankIC"] for m in
                [json.loads((d / "metrics.json").read_text()) for d in sorted(C.results_root().iterdir())
                 if (d / "metrics.json").exists()]
                if m.get("run", {}).get("stage") == a.stage and not m["run"].get("shuffle_label")]
        shuf_block += ["",
                       "打乱档 RankIC 均值 %.4f（n=%d）vs 真实档 RankIC 均值 %.4f（n=%d）"
                       % (st.mean([x["prediction"]["RankIC"] for x in shuf]), len(shuf),
                          st.mean(real) if real else float("nan"), len(real))]

    diff = []
    if ("clean", "") in data and ("levkept", "sensitivity_leverage_kept") in data:
        c1 = [float(FIELDS[1][1](m)) for m in data[("clean", "")].get("1x", [])]
        l1 = [float(FIELDS[1][1](m)) for m in data[("levkept", "sensitivity_leverage_kept")].get("1x", [])]
        ce = [float(FIELDS[7][1](m)) for m in data[("clean", "")].get("1x", [])]
        le = [float(FIELDS[7][1](m)) for m in data[("levkept", "sensitivity_leverage_kept")].get("1x", [])]
        if c1 and l1:
            diff = ["## 主口径 vs 敏感性臂（1x 档）", "",
                    "| 指标 | clean (主口径, n=%d 种子) | levkept (敏感性, n=%d) | 差 |" % (len(c1), len(l1)),
                    "|---|---|---|---|",
                    "| RankIC | %.4f | %.4f | %+.4f |" % (st.mean(c1), st.mean(l1), st.mean(l1) - st.mean(c1)),
                    "| 扣费后超额年化 | %.4f | %.4f | %+.4f |" % (st.mean(ce), st.mean(le),
                                                                 st.mean(le) - st.mean(ce)),
                    ""]

    text = (("# 加密货币 baseline 汇总（stage=%s）" % a.stage) + NL + NL + CAPTION + NL + NL
            + "## 5 种子 x 2 成本档 均值 +- 标准差" + NL + NL + table + NL + NL
            + NL.join(diff) + NL
            + NL.join(per_run) + NL + NL + NL.join(shuf_block) + NL)
    print(table)
    out = Path(a.out) if a.out else (C.results_root() / ("summary_%s.md" % a.stage))
    out.write_text(text)
    (C.results_root() / ("summary_%s.json" % a.stage)).write_text(json.dumps(blob, indent=2))
    print(NL + "[summarize] written " + str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
