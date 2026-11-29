from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
P=Path("/mnt/storage/chenxi/quant/project")
W=Path.cwd()
U=P/"data/us"
sys.path.insert(0,str(W/"src"))
import cn_metrics as mt
import us_common as uc
for market, year, account in (("cn",238,1e8),("us",252,1e8)):
    parent=P/"results"/market
    d=next(x for x in (P/"data"/market/"processed").glob("default_full*") if x.name in {"default_full","default_full_sp500"})
    label=pd.read_parquet(d/"label_raw.parquet")["LABEL0"]
    for tier in ("1x","2x"):
        result=parent/f"{market}_full_default_s0_{tier}"
        old=json.loads((result/"metrics.json").read_text())
        pred=pd.read_parquet(result/"predictions.parquet")["score"]
        dec=mt.decile_analysis(pred,label,old["backtest"]["cost"],account,
             risk_fn=mt.risk if market=="cn" else uc.risk_us)
        dec.pop("_series",None)
        fn=W/"logs"/f"{market}_old_prediction_decile_{tier}.json"
        fn.write_text(json.dumps({"previous_decile":old["decile"],"fixed_decile":dec,"unchanged_prediction_count":len(pred)},indent=2))
        print(market,tier,"old/fixed decile long-short net",
              old["decile"]["long_short"]["net"]["annualized_return"],dec["long_short"]["net"]["annualized_return"],flush=True)
cal=pd.DatetimeIndex((U/"qlib_bin/calendars/day.txt").read_text().split())
current={l.split()[0] for l in (U/"qlib_bin/instruments/sp500.txt").read_text().splitlines() if l.strip()}
raw=pd.read_csv(U/"meta/SP500_history.csv", keep_default_na=False)
latest=max(raw["start_date"].max(),raw["end_date"].max())
total=np.zeros(len(cal),dtype=int); available=total.copy(); has_bin=total.copy()
missing=set(); matched=set(); bars={}
for row in raw.itertuples(index=False):
    if row.start_date>str(cal[-1].date()) or row.end_date and row.end_date<"2010-01-01": continue
    lo=cal.searchsorted(pd.Timestamp(row.start_date))
    hi=cal.searchsorted(pd.Timestamp(row.end_date),side="right") if row.end_date else len(cal)
    if hi<=lo:continue
    ticker=row.ticker.strip().upper().replace(".","-")
    total[lo:hi]+=1
    path=U/"qlib_bin/features"/ticker.lower()/"close.day.bin"
    if ticker not in current or not path.is_file():
        missing.add(ticker)
        continue
    matched.add(ticker)
    if ticker not in bars:
        a=np.fromfile(path,dtype="<f4")
        arr=np.zeros(len(cal),dtype=int)
        start=int(a[0])
        arr[start:start+len(a)-1]=np.isfinite(a[1:])
        bars[ticker]=arr
    has_bin[lo:hi]+=1
    available[lo:hi]+=bars[ticker][lo:hi]
valid=(cal>=pd.Timestamp("2021-01-01"))&(cal<=pd.Timestamp(latest))&(total>0)
coverage=available[valid]/total[valid]
result={"archive_latest_effective_date":latest,"historical_symbols_absent":len(missing),
        "historical_symbols_with_bars":len(matched),"test_overlap_days":int(valid.sum()),
        "test_coverage_min_median_max":[float(np.min(coverage)),float(np.median(coverage)),float(np.max(coverage))],
        "coverage_checkpoints":[{"day":str(d.date()),"historical_count":int(total[i]),"available_count":int(available[i])} for i,d in enumerate(cal) if str(d.date()) in {"2010-01-04","2019-01-02","2021-01-04","2023-01-03","2025-01-02","2026-08-18","2026-10-30"}],
        "missing_symbols":sorted(missing)}
(W/"logs/us_pit_availability.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="missing_symbols"},indent=2),flush=True)
