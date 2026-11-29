from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
r=Path.cwd(); p=Path("/mnt/storage/chenxi/quant/project")
sys.path.insert(0,str(r/"src"))
from cn_metrics import block_bootstrap,daily_ic
def read(path):return json.loads(path.read_text())
def mean(a):return float(np.mean(a))
def stat(a):return {"mean":mean(a),"std":float(np.std(a,ddof=1)) if len(a)>1 else None,"values":a}
def panel_ci(daily,scale):
    x=pd.concat(daily,axis=1)
    if x.isna().any().any():raise ValueError("Daily cohorts have missing or misaligned rows")
    return block_bootstrap(x.mean(axis=1),lambda z:float(z.mean()*scale),block=21,n_resamples=1000,seed=20260101)
b=r/"data/us/qlib_bin_benchfix"
cal=pd.DatetimeIndex((b/"calendars/day.txt").read_text().split())
vals=np.fromfile(b/"features/^gspc/close.day.bin",dtype="<f4")
assert vals[0]==0 and np.isfinite(vals[1:]).all()
ret=pd.Series(vals[1:].astype(float),index=cal).pct_change(fill_method=None)
repaired_dates=pd.DatetimeIndex(read(r/"logs/us_benchmark_repair.json")["affected_return_dates"])
def verify_rows(outputs,market,suffix):
    a,b=outputs
    assert a.index.equals(b.index)
    assert np.array_equal(a.to_numpy(),b.to_numpy(),equal_nan=True),(market,suffix)
    assert a.index.is_unique and a.index.is_monotonic_increasing,(market,suffix)
def collect(market,tag="",seeds=(0,1,2,3,4),reconcile=False,legacy=False):
    n=238 if market=="cn" else 252
    out={}; scores={}
    for tier in ("1x","2x"):
        old=[]; fixed=[]; predictions=[]; corrected=[]; daily=[]; adjusted_daily=[]; raw_intervals=[]
        for seed in seeds:
            rid=f"{market}_full_default"+(f"_{tag}" if tag else "")+f"_s{seed}_{tier}"
            folder=r/"results"/market/rid
            m=read(folder/"metrics.json")
            assert set(("train","valid","test"))==set(m["run"]["label_segments"])
            val=float(m["backtest"]["net"]["excess_vs_benchmark"]["annualized_return"])
            fixed.append(val)
            predictions.append(float(m["prediction"]["RankIC"]))
            d=pd.read_csv(folder/"portfolio_daily.csv",index_col=0,parse_dates=True)
            assert len(d)==m["backtest"]["n_days"] and d.index.is_unique and d.index.is_monotonic_increasing
            s=d["net_excess"]
            assert abs(s.mean()*n-val)<1e-10,(market,tier,seed)
            daily.append(s)
            raw_intervals.append(m["bootstrap"]["annualized_net_excess"]["ci95"])
            if reconcile:
                assert not d.loc[repaired_dates,"benchmark"].any()
                d.loc[repaired_dates,"benchmark"]=ret.loc[repaired_dates]
                d["net_excess"]=d["net"]-d["benchmark"]
                corrected.append(float(d["net_excess"].mean()*n))
                adjusted_daily.append(d["net_excess"])
                d.to_csv(folder/"portfolio_daily_benchmark_corrected.csv")
            if legacy:old.append(float(read(p/"results"/market/rid/"metrics.json")["backtest"]["net"]["excess_vs_benchmark"]["annualized_return"]))
            scores.setdefault(seed,[]).append(pd.read_parquet(folder/"predictions.parquet")["score"])
        x={"RankIC":stat(predictions),"annual_net_excess":stat(fixed),"annual_net_excess_joint_ci":panel_ci(daily,n)["ci95"],
           "per_seed_ci":raw_intervals}
        if legacy:x.update({"legacy_net_excess":stat(old),"delta_pp":100*(mean(fixed)-mean(old))})
        if reconcile:x.update({"benchmark_corrected_net_excess":stat(corrected),"benchmark_corrected_ci":panel_ci(adjusted_daily,n)["ci95"]})
        out[tier]=x
    for seed,v in scores.items():verify_rows(v,market,(tag,seed))
    return out
if sys.argv[1]=="grid":
    final={m:collect(m,reconcile=(m=="us"),legacy=True) for m in ("cn","us")}
else:
    arms=("sp500pit_external","sp500current_external")
    seeds=tuple(int(i) for i in sys.argv[2].split(","))
    final={m:collect("us",m,seeds) for m in arms}
    for a in arms:
        final[a]["terminal_holding_audit"]={f"s{s}_{t}":read(r/"logs"/f"{a}_{s}_{t}_position_audit.json")["post_final_quote_holdings"] for s in seeds for t in ("1x","2x")}
path=r/"logs"/("review_full_grid.json" if sys.argv[1]=="grid" else "review_pit_"+sys.argv[2].replace(",","_")+".json")
path.write_text(json.dumps(final,indent=2)+"\n")
print(json.dumps({a:{t:{k:v for k,v in final[a][t].items() if k!="per_seed_ci"} for t in ("1x","2x")} for a in final}))