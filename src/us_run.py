"""One-command US baseline: instruments -> dataset -> train -> backtest -> metrics -> artifacts.

Mirrors src/cn_run.py (same metric set, same artifact set, same seed x cost-tier grid) but
carries its own provenance text: the US market has no price limits, the annualisation is
252 sessions/year, and the benchmark is ^gspc. Reused unchanged from the A-share pipeline:
cn_model (LGBM fit/predict), cn_metrics (IC / decile / bootstrap), cn_dataset (via
us_dataset, which rebinds its path handle to us_common).

    python src/us_run.py --stage full                       # 5 seeds x 2 cost tiers = 10 runs
    python src/us_run.py --stage full --tag c50 --market sp500c50 --seeds 0 --cost-tiers 1x
    python src/us_run.py --stage full --shuffle-label --shuffle-seed 1 --tag shuffle1 --seeds 0 --cost-tiers 1x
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
import us_backtest as BT
import us_common as C
import us_dataset as DS

MT.PERIODS = C.US_SESSIONS  # cn_metrics.sharpe_annualized / cost_drag -> 252 for the US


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


def run_metrics_id(eff, seed, tier, tag, shuffle):
    return C.run_id(eff["stage"], seed, tier, tag=tag if tag is not None else ("shuffle" if shuffle else ""),
                    arm=eff["preprocess"])


def one_run(eff, seed, tier, frames_all, raw_label, shuffle=False, shuffle_seed=None, tag=""):
    t0 = time.time()
    segs = eff["segments"]
    frames = frames_all
    model, pred, minfo = MD.train_and_predict(eff, seed, frames, shuffle_label=shuffle, shuffle_seed=shuffle_seed)
    labels = C.slice_segment(raw_label, eff["label_segments"]["test"])[eff["label"]["name"]]
    rid = run_metrics_id(eff, seed, tier, tag, shuffle)

    ic, ric = MT.daily_ic(pred, labels)
    metrics = {
        "run": {
            "run_id": rid,
            "market": eff["market"],
            "universe": eff["universe"]["market"],
            "universe_pit": bool(eff["universe"].get("pit", False)),
            "arm": eff["preprocess"],
            "stage": eff["stage"],
            "seed": int(seed),
            "cost_tier": tier,
            "shuffle_label": bool(shuffle),
            "shuffle_seed": (None if shuffle_seed is None else int(shuffle_seed)),
            "segments": segs,
            "label_segments": eff["label_segments"],
            "label_lookahead_sessions": eff["label_lookahead_sessions"],
            "fit_window": [eff["features"]["fit_start_time"], eff["features"]["fit_end_time"]],
        },
        "prediction": MT.ic_summary(ic, ric),
    }

    report, _ = BT.run_backtest(eff, tier, pred, segs["test"][0], segs["test"][1])
    gross = report["return"].astype(float)
    cost = report["cost"].astype(float)
    net = gross - cost
    bench = report["bench"].astype(float)
    metrics["backtest"] = {
        "benchmark": eff["backtest"]["benchmark"],
        "topk": eff["backtest"]["topk"],
        "n_drop": eff["backtest"]["n_drop"],
        "cost": eff["costs"]["tiers"][tier],
        "limit_threshold": eff["costs"].get("limit_threshold"),
        "price_limit_policy": "disabled: limit_threshold=None -> qlib exchange limit_type=LT_NONE. "
                              "The US has no daily price-limit mechanism (the A-share 9.5% band does not "
                              "apply); only NaN-close suspensions can block a fill.",
        "n_days": int(len(report)),
        "turnover_mean": float(report["turnover"].mean()),
        "gross": {
            "cum_return": float((1 + gross).prod() - 1),
            "risk": C.risk_us(gross),
            "excess_vs_benchmark": C.risk_us(gross - bench),
        },
        "net": {
            "cum_return": float((1 + net).prod() - 1),
            "risk": C.risk_us(net),
            "excess_vs_benchmark": C.risk_us(net - bench),
        },
        "benchmark_risk": C.risk_us(bench),
        "cost_drag_annualized": float(cost.mean() * C.US_SESSIONS),
        "definition": "daily return = qlib gross return; cost = qlib cost/account; net = return - cost. "
                      "risk = qlib.contrib.evaluate.risk_analysis formula (sum accumulation: "
                      "annualized_return=mean*N, information_ratio=mean/std*sqrt(N), max_drawdown on the "
                      "summed curve) evaluated with N=252 US sessions/year; the N=238 values qlib 0.9.7 "
                      "would use are included as *_N238_qlib_default keys so results stay comparable "
                      "with results/cn.",
    }

    dec = MT.decile_analysis(pred, labels, eff["costs"]["tiers"][tier],
                             float(eff["backtest"]["account"]), int(eff["evaluation"]["n_groups"]),
                             risk_fn=C.risk_us)
    dec.pop("_series", None)
    metrics["decile"] = dec

    bs = eff["evaluation"]["bootstrap"]
    metrics["bootstrap"] = {
        "annualized_net_excess": MT.block_bootstrap(net - bench, lambda a: float(a.mean() * C.US_SESSIONS),
                int(bs["block"]), int(bs["n_resamples"]), int(bs["seed"])),
        "rank_ic_mean": MT.block_bootstrap(ric, lambda a: float(a.mean()),
                                           int(bs["block"]), int(bs["n_resamples"]), int(bs["seed"])),
        "sharpe_net_after_cost": MT.block_bootstrap(net, MT.sharpe_annualized,
                                                    int(bs["block"]), int(bs["n_resamples"]), int(bs["seed"])),
        "definition": "circular block bootstrap on daily series, block=21 trading days, 1000 resamples, "
                      "95%% percentile CI; sharpe = mean/std(ddof=1)*sqrt(252) of the after-cost TopK "
                      "daily return",
    }

    out = artifact_dir(rid)
    snap = dict(eff)
    snap["run"] = metrics["run"]
    (out / "config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False, allow_unicode=True))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    pq = pred.rename("score").to_frame()
    pq.index.names = ["datetime", "instrument"]
    pq.to_parquet(out / "predictions.parquet")
    pd.DataFrame({"gross": gross, "net": net, "benchmark": bench, "net_excess": net - bench,
                  "turnover": report["turnover"], "cost": cost}).to_csv(out / "portfolio_daily.csv")
    run_info = {
        "run_id": rid,
        "market": eff["market"],
        "universe": eff["universe"]["market"],
        "stage": eff["stage"],
        "seed": int(seed),
        "cost_tier": tier,
        "shuffle_label": bool(shuffle),
        "shuffle_seed": (None if shuffle_seed is None else int(shuffle_seed)),
        "arm": eff["preprocess"],
        "project_git_commit": C.project_commit(),
        "pyqlib_commit": C.pyqlib_commit(),
        "pyqlib_version": C.qlib_version(),
        "provider_uri": eff["qlib"]["provider_uri"],
        "region": eff["qlib"]["region"],
        "data_sha256": C.data_sha256(),
        "model": minfo,
        "n_features": int(frames["train"]["feature"].shape[1]),
        "n_instruments": int(pred.index.get_level_values("instrument").nunique()),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_seconds": round(time.time() - t0, 1),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str))
    plot_curves(
        {
            "TopK gross (before cost)": (1 + gross).cumprod(),
            "TopK net (after cost)": (1 + net).cumprod(),
            "benchmark " + str(eff["backtest"]["benchmark"]): (1 + bench).cumprod(),
        },
        out / "cumulative_return.png",
        "us %s %s seed=%d tier=%s %s" % (eff["stage"], eff["universe"]["market"], seed, tier,
                                         "SHUFFLED-LABEL" if shuffle else ""),
    )

    p, b = metrics["prediction"], metrics["backtest"]
    print(
        "[run] %s | IC %.4f RankIC %.4f ICIR %.4f RankICIR %.4f | net AR %.4f IR %.3f MDD %.4f | "
        "excess_AR_net %.4f | turnover %.4f | RankIC 95%%CI [%.4f, %.4f] | Sharpe(after cost) 95%%CI "
        "[%.3f, %.3f] | %.1fs"
        % (
            rid, p["IC"], p["RankIC"], p["ICIR"], p["RankICIR"],
            b["net"]["risk"]["annualized_return"], b["net"]["risk"]["information_ratio"],
            b["net"]["risk"]["max_drawdown"],
            b["net"]["excess_vs_benchmark"]["annualized_return"],
            b["turnover_mean"],
            metrics["bootstrap"]["rank_ic_mean"]["ci95"][0], metrics["bootstrap"]["rank_ic_mean"]["ci95"][1],
            metrics["bootstrap"]["sharpe_net_after_cost"]["ci95"][0],
            metrics["bootstrap"]["sharpe_net_after_cost"]["ci95"][1],
            run_info["duration_seconds"],
        ),
        flush=True,
    )
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--preprocess", default=None, choices=["default", "robustz"])
    ap.add_argument("--market", default=None, help="override universe.instruments (sp500 / sp500c50)")
    ap.add_argument("--seeds", default=None, help="comma separated, default from config")
    ap.add_argument("--cost-tiers", default=None, help="comma separated, default from config")
    ap.add_argument("--shuffle-label", action="store_true")
    ap.add_argument("--shuffle-seed", type=int, default=None)
    ap.add_argument("--tag", default=None, help="run-id tag (e.g. c50, shuffle1)")
    ap.add_argument("--exp-name", default=None, help="mlflow experiment name (per-job)")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args(argv)

    eff = C.effective_config(C.load_config(args.config), args.stage, args.preprocess, market=args.market)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [int(s) for s in eff["seeds"]]
    tiers = args.cost_tiers.split(",") if args.cost_tiers else list(eff["cost_tiers"])
    for t in tiers:
        assert t in eff["costs"]["tiers"], "unknown cost tier: %s" % t
    tag = args.tag if args.tag is not None else ("shuffle" if args.shuffle_label else "")
    if args.exp_name:
        C.EXP_NAME[0] = args.exp_name

    C.init_qlib(eff)  # qlib.workflow.R (LGBModel.fit logging) needs an init in this process
    print("[run] market=%s universe=%s stage=%s arm=%s seeds=%s tiers=%s segments=%s"
          % (eff["market"], eff["universe"]["market"], eff["stage"], eff["preprocess"], seeds, tiers,
             eff["segments"]), flush=True)
    meta = DS.ensure_dataset(eff, force=args.force_rebuild)
    audit = meta.get("fit_audit", {})
    print("[run] PREPROCESS %s" % json.dumps({k: audit.get(k) for k in
          ("arm", "infer_processors", "learn_processors", "fit_start_time", "fit_end_time")}), flush=True)
    if args.build_only:
        print("[run] --build-only: dataset ready, stop before training", flush=True)
        return 0

    features, label_train, raw_label = DS.load_cache_frames(eff)
    frames_all, label_segments, lookahead = DS.prepare_segments(eff, features, label_train)
    eff["label_segments"] = label_segments
    eff["label_lookahead_sessions"] = lookahead
    print("[run] label windows: %s (lookahead %d sessions)" % (label_segments, lookahead), flush=True)
    print("[run] rows by segment: %s" % {k: len(frame) for k, frame in frames_all.items()}, flush=True)
    del features, label_train

    summary = []
    for seed in seeds:
        for tier in tiers:
            summary.append(one_run(eff, seed, tier, frames_all, raw_label, shuffle=args.shuffle_label,
                                   shuffle_seed=args.shuffle_seed, tag=tag))
    print("[run] DONE %d run(s): %s" % (len(summary), [m["run"]["run_id"] for m in summary]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
