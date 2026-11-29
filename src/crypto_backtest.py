"""TopkDropout backtest for crypto through qlib's simulator.

Same shape as us_backtest, with two crypto-specific exchange settings:
  * limit_threshold = None  -> qlib limit_type LT_NONE (24/7 market, no price limits)
  * trade_unit = 1          -> one coin is the minimum lot, not the A-share 100-share board lot
No benchmark is handed to qlib: the benchmark here is an equal-weight portfolio of the
monthly pool, which is not a qlib instrument; crypto_run computes the excess against it.
"""
from __future__ import annotations

from qlib.backtest import backtest


def exchange_kwargs(cfg, tier):
    cost = cfg["costs"]["tiers"][tier]
    lt = cfg["costs"].get("limit_threshold", None)
    return {
        "limit_threshold": None if lt is None else float(lt),
        "deal_price": cfg["backtest"]["deal_price"],
        "open_cost": float(cost["open_cost"]),
        "close_cost": float(cost["close_cost"]),
        "min_cost": float(cost["min_cost"]),
        "trade_unit": int(cfg["backtest"].get("trade_unit", 1)),
    }


def run_backtest(eff, tier, signal, start_time, end_time):
    strategy = {
        "class": eff["backtest"]["strategy"],
        "module_path": "qlib.contrib.strategy",
        "kwargs": {"signal": signal, "topk": int(eff["backtest"]["topk"]),
                   "n_drop": int(eff["backtest"]["n_drop"])},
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