import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path.cwd()
sys.path.insert(0,str(root/"src"))
import us_run,us_common,us_backtest
import settled_topk
seed=sys.argv[1]
tag=sys.argv[2] if len(sys.argv)>2 else "sp500pit_settled"
provider=root/"data/us/qlib_bin_external"
manifest=json.loads((root/"logs/external_pit_manifest.json").read_text())
us_common.data_sha256=lambda:manifest["data_sha256"]
cal=pd.DatetimeIndex((provider/"calendars/day.txt").read_text().split())
last_trade=pd.read_csv(root/"logs/external_ohlcv_coverage.csv",parse_dates=["last_trade"]).set_index("ticker").last_trade.to_dict()
events=[]
for when,ticker,cash,replacement,ratio,source in json.loads((root/"logs/verified_us_corporate_actions.json").read_text()):
    day=pd.Timestamp(when)
    if day not in cal or day<=last_trade[ticker]:
        raise ValueError(f"Settlement precedes a tradable quote for {ticker}")
    f=np.fromfile(provider/"features"/ticker.lower()/"factor.day.bin",dtype="<f4")
    factor=float(f[1+cal.get_loc(last_trade[ticker])-int(f[0])])
    if not np.isfinite(factor) or factor<=0: raise ValueError("Invalid terminal factor for "+ticker)
    events.append(dict(date=when,ticker=ticker,cash=cash,replacement=replacement,ratio=ratio,
                       last_factor=factor,source=source))
saved=root/"results/us"/f"us_full_default_sp500pit_external_s{seed}_1x"
pred=pd.read_parquet(saved/"predictions.parquet")["score"]
minfo=json.loads((saved/"run_info.json").read_text())["model"]
def fixed_prediction(eff, seed, frames, **kwargs):
    assert frames["test"].index.equals(pred.index)
    return None,pred,minfo
us_run.MD.train_and_predict=fixed_prediction
base_qlib=us_backtest.backtest
def with_settlement(*args,**kwargs):
    strategy=kwargs["strategy"]
    strategy["class"]="SettledTopk"
    strategy["module_path"]="settled_topk"
    strategy["kwargs"]["settlements"]=events
    return base_qlib(*args,**kwargs)
us_backtest.backtest=with_settlement

base_bt=us_backtest.run_backtest
def audited(eff,tier,signal,start,end):
    settled_topk.settlement_log.clear()
    report,positions=base_bt(eff,tier,signal,start,end)
    late={}
    for date,pos in positions.items():
        for code in pos.get_stock_list():
            if code in last_trade and pd.Timestamp(date)>last_trade[code]:
                x=late.setdefault(code,{"first_stranded_day":str(pd.Timestamp(date).date()),"last_trade":str(last_trade[code].date()),"n_days":0})
                x["n_days"]+=1
                x["value"]=float(pos.get_stock_amount(code)*pos.get_stock_price(code))
    record={"unsettled_terminal_holdings":late,"applied_events":settled_topk.settlement_log}
    (root/"logs"/f"{tag}_{seed}_{tier}_position_audit.json").write_text(json.dumps(record,indent=2)+"\n")
    print("corporate actions",tier,"settled",[e["ticker"] for e in settled_topk.settlement_log],"unresolved",list(late),flush=True)
    return report,positions
us_backtest.run_backtest=audited
sys.exit(us_run.main(["--stage","full","--config",str(root/"logs/sp500pit_external.yaml"),"--seeds",seed,"--tag",tag,"--exp-name",tag]))
