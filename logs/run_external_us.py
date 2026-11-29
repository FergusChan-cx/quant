import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path.cwd()
sys.path.insert(0,str(root/"src"))
import us_run
import us_common
import us_backtest
arm,seeds=sys.argv[1:3]
manifest=json.loads((root/"logs/external_pit_manifest.json").read_text())
base=us_common.data_sha256
def data_sha():
    return manifest["data_sha256"]
us_common.data_sha256=data_sha

last_trade=pd.read_csv(root/"logs/external_ohlcv_coverage.csv",parse_dates=["last_trade"]).set_index("ticker").last_trade.to_dict()
base_bt=us_backtest.run_backtest
def audited_backtest(eff,tier,signal,start,end):
    provider=Path(eff["qlib"]["provider_uri"])
    v=np.fromfile(provider/"features/^gspc/close.day.bin",dtype="<f4")
    cal=pd.DatetimeIndex((provider/"calendars/day.txt").read_text().split())
    i=cal.searchsorted(pd.Timestamp(start))-1
    j=cal.searchsorted(pd.Timestamp(end),side="right")
    if int(v[0])!=0 or len(v)!=len(cal)+1 or i<0 or not np.isfinite(v[1+i:1+j]).all():
        raise ValueError("Benchmark closes incomplete across backtest window")
    report,positions=base_bt(eff,tier,signal,start,end)
    late={}
    for date,pos in positions.items():
        for code in pos.get_stock_list():
            if code in last_trade and pd.Timestamp(date)>last_trade[code]:
                if code not in late:
                    late[code]={"first_stranded_day":str(pd.Timestamp(date).date()),"n_days":0,"last_trade":str(last_trade[code].date())}
                x=late[code]
                x["n_days"]+=1
                x["last_stranded_day"]=str(pd.Timestamp(date).date())
                x["total_value_on_last_day"]=float(pos.get_stock_amount(code)*pos.get_stock_price(code))
    (root/"logs"/f"{arm}_{seen_seed[0]}_{tier}_position_audit.json").write_text(json.dumps({"post_final_quote_holdings":late},indent=2))
    return report,positions
us_backtest.run_backtest=audited_backtest
base_fit=us_run.MD.train_and_predict
last_key=None
last_fit=None
seen_seed=[None]
def train_once(eff, seed, frames, **kwargs):
    global last_key,last_fit
    key=(seed, id(frames["train"]), tuple(sorted(kwargs.items())))
    if key!=last_key:
        last_fit=base_fit(eff,seed,frames,**kwargs)
        last_key=key
    seen_seed[0]=seed
    return last_fit
us_run.MD.train_and_predict=train_once
sys.exit(us_run.main(["--stage","full","--config",str(root/"logs"/(arm+".yaml")),"--seeds",seeds,
                      "--tag",arm,"--exp-name",arm]))
