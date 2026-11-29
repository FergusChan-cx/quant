from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
r=Path.cwd()
sys.path.insert(0,str(r/"src"))
from cn_metrics import block_bootstrap
PIT="sp500pit_settled_v2"
CTRL="sp500current_external"
out={}
for t in ("1x","2x"):
    d={}; x={}
    for arm in (CTRL,PIT):
        run=r/"results/us"/f"us_full_default_{arm}_s0_{t}"
        m=json.loads((run/"metrics.json").read_text())
        audit=json.loads((r/"logs"/f"{arm}_0_{t}_position_audit.json").read_text())
        assert not audit.get("unsettled_terminal_holdings",audit.get("post_final_quote_holdings"))
        d[arm]=pd.read_csv(run/"portfolio_daily.csv",index_col=0,parse_dates=True)
        x[arm]={"net_excess":m["backtest"]["net"]["excess_vs_benchmark"]["annualized_return"],
                "ci":m["bootstrap"]["annualized_net_excess"]["ci95"],"rankic":m["prediction"]["RankIC"],
                "rankic_ci":m["bootstrap"]["rank_ic_mean"]["ci95"],
                "turnover":m["backtest"]["turnover_mean"],
                "settled":[e["ticker"] for e in audit.get("applied_events",[])],
                "days":len(d[arm])}
    assert d[PIT].index.equals(d[CTRL].index)
    assert np.array_equal(d[PIT].benchmark.to_numpy(),d[CTRL].benchmark.to_numpy())
    a=d[PIT].net_excess-d[CTRL].net_excess
    x["pit_minus_current"]=block_bootstrap(a,lambda z:float(z.mean()*252), block=21,n_resamples=1000,seed=20260101)
    out[t]=x
(r/"logs/us_pit_seed0_accepted_comparison.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out))