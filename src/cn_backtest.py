"""TopkDropout backtest through qlib's simulator with A-share cost tiers."""
from __future__ import annotations

from qlib.backtest import backtest


def run_backtest(eff, tier, signal, start_time, end_time):
    cost = eff["costs"]["tiers"][tier]
    strategy = {
        "class": eff["backtest"]["strategy"],
        "module_path": "qlib.contrib.strategy",
        "kwargs": {"signal": signal, "topk": int(eff["backtest"]["topk"]),
                   "n_drop": int(eff["backtest"]["n_drop"]), "forbid_all_trade_at_limit": False},
    }
    executor = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    exchange_kwargs = {
        "limit_threshold": float(eff["costs"]["limit_threshold"]),
        "deal_price": eff["backtest"]["deal_price"],
        "open_cost": float(cost["open_cost"]),
        "close_cost": float(cost["close_cost"]),
        "min_cost": float(cost["min_cost"]),
    }
    pmd, indicators = backtest(
        start_time,
        end_time,
        strategy=strategy,
        executor=executor,
        benchmark=eff["backtest"]["benchmark"],
        account=float(eff["backtest"]["account"]),
        exchange_kwargs=exchange_kwargs,
    )
    report, positions = pmd["1day"]
    report = report.copy()
    report.attrs["exchange_kwargs"] = exchange_kwargs
    return report, positions
