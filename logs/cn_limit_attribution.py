import json,sys
from pathlib import Path
import pandas as pd
root=Path.cwd()
sys.path.insert(0,str(root/"src"))
import cn_backtest as bt
import cn_common as c
import cn_metrics as mt
eff=c.effective_config(c.load_config(),"full")
c.init_qlib(eff)
new=bt.backtest
def legacy(*args,**kwargs):
    assert kwargs["strategy"]["kwargs"]["forbid_all_trade_at_limit"] is False
    kwargs["strategy"]["kwargs"]["forbid_all_trade_at_limit"]=True
    return new(*args,**kwargs)
bt.backtest=legacy
out={}
for t in ("1x","2x"):
    d=root/"results"/"cn"/f"cn_full_default_s0_{t}"
    pred=pd.read_parquet(d/"predictions.parquet")["score"]
    report,_=bt.run_backtest(eff,t,pred,*eff["segments"]["test"])
    legacy_net=report["return"]-report["cost"]-report["bench"]
    post=pd.read_csv(d/"portfolio_daily.csv",index_col=0,parse_dates=True)["net_excess"]
    assert legacy_net.index.equals(post.index)
    out[t]={"same_prediction_prior_order_rule":float(legacy_net.mean()*mt.PERIODS),
            "corrected_directional_rule":float(post.mean()*mt.PERIODS),
            "rule_delta_pp":float((post-legacy_net).mean()*mt.PERIODS*100)}
(root/"logs/cn_limit_attribution.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out),flush=True)