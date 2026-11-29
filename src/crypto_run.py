"""One-command crypto baseline: dataset -> train -> backtest -> metrics -> artifacts.

Mirrors src/us_run.py (same metric set, same artifact set, same seed x cost-tier grid).
Reused unchanged from the A-share pipeline: cn_model (LGBM fit/predict), cn_metrics
(IC / decile / block bootstrap), cn_dataset (via crypto_dataset).

    python src/crypto_run.py --stage full --arm clean            # MAIN: 5 seeds x 2 tiers
    python src/crypto_run.py --stage full --arm levkept --tag sensitivity_leverage_kept \
        --seeds 0 --cost-tiers 1x                                # SENSITIVITY arm
    python src/crypto_run.py --stage full --arm clean --shuffle-label --shuffle-seed 1 \
        --tag shuffle1 --seeds 0 --cost-tiers 1x
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import yaml

import cn_metrics as MT
import cn_model as MD
import crypto_backtest as BT
import crypto_common as C
import crypto_dataset as DS

MT.PERIODS = C.CRYPTO_SESSIONS  # cn_metrics.sharpe_annualized / ic_summary -> 365


def artifact_dir(rid):
    d = C.results_root() / rid
    d.mkdir(parents=True, exist_ok=True)
    return d


def plot_curves(curves, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=130)
    for label, series in curves.items():
        ax.plot(series.index, series.values, label=label, linewidth=1.2)
    ax.set_title(title)
    ax.set_ylabel("cumulative return (x)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def one_run(eff, seed, tier, frames_all, raw_label, shuffle=False, shuffle_seed=None, tag=""):
    t0 = time.time()
    segs = eff["segments"]
    frames = {k: C.slice_segment(frames_all, segs[k]) for k in ("train", "valid", "test")}
    model, pred, minfo = MD.train_and_predict(eff, seed, frames, shuffle_label=shuffle,
                                              shuffle_seed=shuffle_seed)
    labels = C.slice_segment(raw_label, segs["test"])["LABEL0"]
    rid = C.run_id(eff["stage"], seed, tier, eff["arm"], tag=tag)

    ic, ric = MT.daily_ic(pred, labels)
    metrics = {
        "run": {
            "run_id": rid,
            "market": eff["market"],
            "universe": eff["arm"],
            "universe_file": eff["universe"]["file"],
            "universe_pit": bool(eff["universe"].get("pit", False)),
            "arm": eff["preprocess"],
            "stage": eff["stage"],
            "seed": int(seed),
            "cost_tier": tier,
            "tag": tag,
            "shuffle_label": bool(shuffle),
            "shuffle_seed": (None if shuffle_seed is None else int(shuffle_seed)),
            "segments": segs,
        },
        "prediction": MT.ic_summary(ic, ric),
    }

    report, _ = BT.run_backtest(eff, tier, pred, segs["test"][0], segs["test"][1])
    gross = report["return"].astype(float)
    cost = report["cost"].astype(float)
    net = gross - cost
    if "bench" in report.columns:
        bench = report["bench"].astype(float)
    else:
        bench = C.benchmark_series(eff).reindex(gross.index).fillna(0.0)
    mine = C.benchmark_series(eff).reindex(bench.index).fillna(0.0)
    cross = {"max_abs_diff_daily": float((bench - mine).abs().max()),
             "corr": float(bench.corr(mine)),
             "note": "qlib's own benchmark series vs the equal-weight series rebuilt "
                     "independently in src/crypto_segments.py bench"}
    if len(bench):
        bench.iloc[0] = 0.0  # qlib's first step has no holding period either
    metrics["backtest"] = {
        "benchmark": eff["backtest"]["benchmark"],
        "benchmark_definition":
            "equal-weight portfolio of this arm's own monthly pool, daily rebalanced, zero "
            "cost: r_t = mean over the members of the pool in month(t) that have a price on "
            "both t-1 and t, of close(t)/close(t-1)-1. Built in src/crypto_segments.py bench, "
            "written as a synthetic qlib instrument " + str(eff["backtest"]["benchmark"]) +
            " (features/" + str(eff["backtest"]["benchmark"]).lower() + "/close.day.bin, "
            "levels in " + str(eff["backtest"]["benchmark_files"][eff["arm"]]) + ") so the "
            "backtester aligns it with the strategy step by step.",
        "benchmark_crosscheck": cross,
        "topk": eff["backtest"]["topk"],
        "n_drop": eff["backtest"]["n_drop"],
        "cost": eff["costs"]["tiers"][tier],
        "limit_threshold": eff["costs"].get("limit_threshold"),
        "price_limit_policy": "disabled: limit_threshold=None -> qlib exchange limit_type=LT_NONE; "
                              "a 24/7 spot market has no daily price-limit mechanism and no T+1.",
        "trade_unit": int(eff["backtest"].get("trade_unit", 1)),
        "n_days": int(len(report)),
        "turnover_mean": float(report["turnover"].mean()),
        "gross": {
            "cum_return": float((1 + gross).prod() - 1),
            "risk": C.risk_crypto(gross),
            "excess_vs_benchmark": C.risk_crypto(gross - bench),
        },
        "net": {
            "cum_return": float((1 + net).prod() - 1),
            "risk": C.risk_crypto(net),
            "excess_vs_benchmark": C.risk_crypto(net - bench),
        },
        "benchmark_risk": C.risk_crypto(bench),
        "benchmark_cum_return": float((1 + bench).prod() - 1),
        "cost_drag_annualized": float(cost.mean() * C.CRYPTO_SESSIONS),
        "definition": "daily return = qlib gross return; cost = qlib cost/account; net = return - cost; "
                      "excess = strategy - equal-weight pool benchmark. risk/convention = "
                      "qlib.contrib.evaluate.risk_analysis (sum accumulation: annualized_return=mean*N, "
                      "information_ratio=mean/std*sqrt(N), max_drawdown on the summed curve) with "
                      "N=365 crypto sessions/year; N=238 qlib-default values kept as "
                      "*_N238_qlib_default for comparability with results/cn and results/us.",
    }

    dec = MT.decile_analysis(pred, labels, eff["costs"]["tiers"][tier],
                             float(eff["backtest"]["account"]), int(eff["evaluation"]["n_groups"]))
    dec.pop("_series", None)
    metrics["decile"] = dec

    bs = eff["evaluation"]["bootstrap"]
    metrics["bootstrap"] = {
        "rank_ic_mean": MT.block_bootstrap(ric, lambda a: float(a.mean()),
                                           int(bs["block"]), int(bs["n_resamples"]), int(bs["seed"])),
        "sharpe_net_after_cost": MT.block_bootstrap(net, MT.sharpe_annualized,
                                                    int(bs["block"]), int(bs["n_resamples"]),
                                                    int(bs["seed"])),
        "definition": "circular block bootstrap on daily series, block=21 trading days, 1000 "
                      "resamples, 95% percentile CI; sharpe = mean/std(ddof=1)*sqrt(365) of the "
                      "after-cost TopK daily return",
    }

    out = artifact_dir(rid)
    snap = dict(eff)
    snap["run"] = metrics["run"]
    (out / "config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False, allow_unicode=True))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    pq = pred.rename("score").to_frame()
    pq.index.names = ["datetime", "instrument"]
    pq.to_parquet(out / "predictions.parquet")
    run_info = {
        "run_id": rid, "market": eff["market"], "universe": eff["arm"],
        "universe_file": eff["universe"]["file"], "stage": eff["stage"],
        "seed": int(seed), "cost_tier": tier, "tag": tag,
        "shuffle_label": bool(shuffle),
        "shuffle_seed": (None if shuffle_seed is None else int(shuffle_seed)),
        "arm": eff["preprocess"],
        "project_git_commit": C.project_commit(),
        "pyqlib_commit": C.pyqlib_commit(),
        "pyqlib_version": C.qlib_version(),
        "provider_uri": eff["qlib"]["provider_uri"],
        "region": eff["qlib"]["region"],
        "data_sha256_of_archive_manifest": C.data_sha256(),
        "model": minfo,
        "n_features": int(frames["train"]["feature"].shape[1]),
        "n_instruments": int(pred.index.get_level_values("instrument").nunique()),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_seconds": round(time.time() - t0, 1),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str))
    plot_curves(
        {"TopK gross (before cost)": (1 + gross).cumprod(),
         "TopK net (after cost)": (1 + net).cumprod(),
         "benchmark " + str(eff["backtest"]["benchmark"]): (1 + bench).cumprod()},
        out / "cumulative_return.png",
        "crypto %s arm=%s seed=%d tier=%s %s" % (eff["stage"], eff["arm"], seed, tier,
                                                 "SHUFFLED-LABEL" if shuffle else ""),
    )

    p, b = metrics["prediction"], metrics["backtest"]
    print("[run] %s | IC %.4f RankIC %.4f ICIR %.4f RankICIR %.4f | net AR %.4f IR %.3f MDD %.4f | "
          "excess_AR_net %.4f (bench AR %.4f) | turnover %.4f | RankIC CI [%.4f, %.4f] | "
          "Sharpe(net) CI [%.3f, %.3f] | %.1fs"
          % (rid, p["IC"], p["RankIC"], p["ICIR"], p["RankICIR"],
             b["net"]["risk"]["annualized_return"], b["net"]["risk"]["information_ratio"],
             b["net"]["risk"]["max_drawdown"],
             b["net"]["excess_vs_benchmark"]["annualized_return"],
             b["benchmark_risk"]["annualized_return"], b["turnover_mean"],
             metrics["bootstrap"]["rank_ic_mean"]["ci95"][0],
             metrics["bootstrap"]["rank_ic_mean"]["ci95"][1],
             metrics["bootstrap"]["sharpe_net_after_cost"]["ci95"][0],
             metrics["bootstrap"]["sharpe_net_after_cost"]["ci95"][1],
             run_info["duration_seconds"]), flush=True)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", default=None, choices=["clean", "levkept"])
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--cost-tiers", default=None)
    ap.add_argument("--shuffle-label", action="store_true")
    ap.add_argument("--shuffle-seed", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args(argv)

    eff = C.effective_config(C.load_config(args.config), args.stage, arm=args.arm)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [int(s) for s in eff["seeds"]]
    tiers = args.cost_tiers.split(",") if args.cost_tiers else list(eff["cost_tiers"])
    for t in tiers:
        assert t in eff["costs"]["tiers"], "unknown cost tier: %s" % t
    tag = args.tag if args.tag is not None else ("shuffle%d" % args.shuffle_seed
                                                 if args.shuffle_label else "")

    C.init_qlib(eff)
    print("[run] market=crypto arm=%s stage=%s seeds=%s tiers=%s tag=%s segments=%s"
          % (eff["arm"], eff["stage"], seeds, tiers, tag, eff["segments"]), flush=True)
    meta = DS.ensure_dataset(eff, force=args.force_rebuild)
    audit = meta.get("fit_audit", {})
    print("[run] PREPROCESS %s" % json.dumps({k: audit.get(k) for k in
          ("arm", "infer_processors", "learn_processors", "fit_start_time", "fit_end_time")}), flush=True)
    if args.build_only:
        print("[run] --build-only: dataset ready, stop before training", flush=True)
        return 0

    frames_all, raw_label = DS.load_pool_masked(eff)
    print("[run] pool frames: %d rows, %d feature columns, %d instruments"
          % (len(frames_all), frames_all["feature"].shape[1],
             frames_all.index.get_level_values("instrument").nunique()), flush=True)

    summary = []
    for seed in seeds:
        for tier in tiers:
            summary.append(one_run(eff, seed, tier, frames_all, raw_label,
                                   shuffle=args.shuffle_label, shuffle_seed=args.shuffle_seed, tag=tag))
    print("[run] DONE %d run(s): %s" % (len(summary), [m["run"]["run_id"] for m in summary]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
