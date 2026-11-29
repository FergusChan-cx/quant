"""TopkDropout backtest for the US, through qlib's simulator.

Same shape as cn_backtest.run_backtest, with one deliberate difference: the exchange
limit_threshold is read as-is from the config and may be None. qlib maps None to
limit_type LT_NONE ("there is no trading limitation", qlib/backtest/exchange.py:259-283),
which is what the US needs: no daily price-limit mechanism exists there. cn_backtest
casts the value with float(), so it cannot express "no limit" -- hence this module
instead of editing it. Only NaN-close rows (suspensions) still block a trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from qlib.backtest import backtest
from qlib.data import D


def exchange_kwargs(cfg, tier):
    cost = cfg["costs"]["tiers"][tier]
    lt = cfg["costs"].get("limit_threshold", None)
    return {
        "limit_threshold": None if lt is None else float(lt),
        "deal_price": cfg["backtest"]["deal_price"],
        "open_cost": float(cost["open_cost"]),
        "close_cost": float(cost["close_cost"]),
        "min_cost": float(cost["min_cost"]),
    }


def check_benchmark(benchmark, start_time, end_time):
    """Reject missing benchmark returns before Qlib can substitute zeros."""
    sessions = pd.DatetimeIndex(D.calendar(start_time=start_time, end_time=end_time, freq="day"))
    if sessions.empty:
        raise ValueError("Backtest window has no trading sessions")
    series = D.features([benchmark], ["$close/Ref($close,1)-1"],
                        start_time=start_time, end_time=end_time, freq="day").iloc[:, 0]
    returns = series.droplevel("instrument").reindex(sessions)
    bad = returns.index[~np.isfinite(returns.to_numpy())]
    if len(bad):
        sample = ", ".join(day.date().isoformat() for day in bad[:10])
        raise ValueError(f"{benchmark} is missing returns on {len(bad)} session(s): {sample}")


def run_backtest(eff, tier, signal, start_time, end_time):
    check_benchmark(eff["backtest"]["benchmark"], start_time, end_time)
    strategy = {
        "class": eff["backtest"]["strategy"],
        "module_path": "qlib.contrib.strategy",
        "kwargs": {"signal": signal, "topk": int(eff["backtest"]["topk"]), "n_drop": int(eff["backtest"]["n_drop"])},
    }
    executor = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    ekw = exchange_kwargs(eff, tier)
    pmd, indicators = backtest(
        start_time,
        end_time,
        strategy=strategy,
        executor=executor,
        benchmark=eff["backtest"]["benchmark"],
        account=float(eff["backtest"]["account"]),
        exchange_kwargs=ekw,
    )
    report, positions = pmd["1day"]
    report = report.copy()
    report.attrs["exchange_kwargs"] = ekw
    return report, positions
