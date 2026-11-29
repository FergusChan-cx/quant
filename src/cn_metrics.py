"""Prediction / portfolio metrics, decile spread, block-bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from qlib.contrib.evaluate import risk_analysis

# qlib 0.9.7 risk_analysis scales a daily series with N=238 sessions/year
# (qlib.contrib.evaluate: Freq.NORM_FREQ_DAY = 238). We use the same scaler so that
# our numbers are directly comparable with the official reproduction of spec 4.1.
PERIODS = 238


def _concat(pred, label):
    df = pd.concat([pred.rename("pred"), label.rename("label")], axis=1, sort=True)
    return df.dropna()


def daily_ic(pred, label):
    """Daily Pearson IC and Spearman RankIC."""
    df = _concat(pred, label)
    ic, ric = {}, {}
    for dt, g in df.groupby(level="datetime"):
        if len(g) < 10:
            continue
        ic[dt] = g["pred"].corr(g["label"])
        ric[dt] = g["pred"].corr(g["label"], method="spearman")
    return pd.Series(ic).dropna(), pd.Series(ric).dropna()


def ic_summary(ic, ric):
    return {
        "IC": float(ic.mean()),
        "IC_std": float(ic.std()),
        "ICIR": float(ic.mean() / ic.std()),
        "RankIC": float(ric.mean()),
        "RankIC_std": float(ric.std()),
        "RankICIR": float(ric.mean() / ric.std()),
        "ICIR_annualized": float(ic.mean() / ic.std() * np.sqrt(PERIODS)),
        "RankICIR_annualized": float(ric.mean() / ric.std() * np.sqrt(PERIODS)),
        "IC_t_stat": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
        "RankIC_t_stat": float(ric.mean() / ric.std() * np.sqrt(len(ric))),
        "n_days": int(len(ic)),
        "definition": {
            "IC": "cross-sectional Pearson corr(prediction, label) per day, then time-series mean",
            "ICIR": "mean(daily IC) / std(daily IC) over the test period; NOT annualised "
                    "(the annualised variant is reported separately as ICIR_annualized = ICIR*sqrt(238))",
            "RankIC": "cross-sectional Spearman corr(prediction, label) per day, then time-series mean",
            "RankICIR": "mean(daily RankIC) / std(daily RankIC); NOT annualised",
            "label": "Ref($close,-2)/Ref($close,-1)-1, i.e. close(t+1) -> close(t+2); dropped NaN",
        },
    }


def risk(returns):
    """qlib risk_analysis on a daily return series (sum-accumulation convention).

    qlib returns a one-column DataFrame (column risk); flatten it to a plain dict.
    """
    s = pd.Series(returns, dtype=float)
    if len(s) < 2:
        return {}
    res = risk_analysis(s)
    if isinstance(res, pd.DataFrame):
        res = res.iloc[:, 0]
    return {str(k): float(v) for k, v in res.items()}


def _order_cost(weights_delta_abs, rate, min_cost, account):
    """Per-order cost: max(value * rate, min_cost) CNY, expressed as a return on account."""
    total = 0.0
    for wt in weights_delta_abs:
        if wt <= 0:
            continue
        total += max(wt * account * rate, min_cost)
    return total / account


def rebalance_cost(weight_changes, cost, account):
    buys = weight_changes.clip(lower=0.0)
    sells = (-weight_changes).clip(lower=0.0)
    return (
        _order_cost(buys, cost["open_cost"], cost["min_cost"], account)
        + _order_cost(sells, cost["close_cost"], cost["min_cost"], account)
    )


def decile_analysis(pred, label, cost, account, n_groups=10, risk_fn=risk):
    """Score-formed equal-weight groups with costs on changes in target weights."""
    scores = pred.dropna().sort_index()
    per_group = {g: {"gross": [], "net": [], "turnover": []} for g in range(n_groups)}
    dates, long_short_costs = [], []
    prev = {g: pd.Series(dtype=float) for g in range(n_groups)}
    for dt, day_scores in scores.groupby(level="datetime"):
        if len(day_scores) < n_groups * 2:
            continue
        dates.append(dt)
        bucket = pd.qcut(day_scores.rank(method="first"), n_groups, labels=False)
        day_labels = label.reindex(day_scores.index)
        trades = []
        for k in range(n_groups):
            members = day_scores.index[bucket == k]
            # Form the group on the score date. A missing realized return
            # makes that day's group return unavailable, not a change of holdings.
            gross = float(day_labels.loc[members].mean(skipna=False))
            weights = pd.Series(1.0 / len(members), index=members.get_level_values("instrument"))
            change = weights.sub(prev[k], fill_value=0.0)
            trades.append(change)
            per_group[k]["gross"].append(gross)
            per_group[k]["net"].append(gross - rebalance_cost(change, cost, account))
            per_group[k]["turnover"].append(float(change.abs().sum()))
            prev[k] = weights
        # The short sleeve reverses its trades: short entries are sells, and covers are buys.
        long_short_costs.append(rebalance_cost(trades[-1].sub(trades[0], fill_value=0.0), cost, account))

    out = {"n_days": len(dates), "groups": {}, "long_short": {}}
    for k in range(n_groups):
        gr = pd.Series(per_group[k]["gross"], index=dates, dtype=float)
        ne = pd.Series(per_group[k]["net"], index=dates, dtype=float)
        out["groups"]["g%d" % (k + 1)] = {
            "gross": risk_fn(gr),
            "net": risk_fn(ne),
            "n_return_days": int(gr.count()),
            "turnover_mean": float(pd.Series(per_group[k]["turnover"], dtype=float).mean()),
        }
    ls_gross = pd.Series(per_group[n_groups - 1]["gross"], index=dates, dtype=float) - pd.Series(
        per_group[0]["gross"], index=dates, dtype=float)
    ls_net = ls_gross - pd.Series(long_short_costs, index=dates, dtype=float)
    out["long_short"] = {
        "definition": "top group long, bottom group short, equal target weights within each sleeve; "
                      "returns require labels for all holdings; fees use changes in signed target weights",
        "gross": risk_fn(ls_gross),
        "net": risk_fn(ls_net),
        "n_return_days": int(ls_gross.count()),
    }
    out["_series"] = {"long_short_gross": ls_gross, "long_short_net": ls_net}
    return out


def block_bootstrap(series, stat_fn, block=21, n_resamples=1000, seed=0, alpha=0.05):
    """Circular block bootstrap; returns point estimate, bootstrap mean and the 95% percentile CI."""
    x = np.asarray(pd.Series(series).dropna().values, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        stats[i] = stat_fn(x[idx])
    lo, hi = np.percentile(stats, [100 * alpha / 2.0, 100 * (1 - alpha / 2.0)])
    return {
        "point_estimate": float(stat_fn(x)),
        "bootstrap_mean": float(stats.mean()),
        "ci95": [float(lo), float(hi)],
        "block": int(block),
        "n_resamples": int(n_resamples),
        "n_observations": int(n),
    }


def sharpe_annualized(x):
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(PERIODS)) if sd > 0 else 0.0
