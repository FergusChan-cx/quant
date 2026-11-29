from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml

root=Path.cwd()
original=Path("/mnt/storage/chenxi/quant/project")
provider=root/"data/us/qlib_bin_benchfix"
logs=root/"logs"
cal=pd.DatetimeIndex((provider/"calendars/day.txt").read_text().split())
current={}
for line in (provider/"instruments/sp500.txt").read_text().splitlines():
    ticker,start,end=line.split()
    current[ticker]=(pd.Timestamp(start),pd.Timestamp(end))

def read_field(symbol, field):
    vals=np.fromfile(provider/"features"/symbol.lower()/f"{field}.day.bin",dtype="<f4")
    offset=int(vals[0])
    return offset, vals[1:].astype(float)

coverage=[]; moves=[]; missing=[]
for ticker in sorted(current.keys()|{"^GSPC","^NDX","^DJI"}):
    offset, close=read_field(ticker,"close")
    dates=cal[offset:offset+len(close)]
    vo, volume=read_field(ticker,"volume")
    if vo!=offset or len(volume)!=len(close):
        raise ValueError(f"Inconsistent close and volume layout: {ticker}")
    quote=np.isfinite(close)&(close>0)
    missing.extend((ticker,d.date().isoformat()) for d in dates[~quote])
    coverage.append({"ticker":ticker,"slots":len(close),"valid_close":int(quote.sum()),
                     "missing_close":int((~quote).sum()),"missing_volume":int((~np.isfinite(volume)).sum()),
                     "zero_volume":int((volume==0).sum()),"coverage":float(quote.sum()/len(cal))})
    chg=pd.Series(np.where(quote,close,np.nan),index=dates).pct_change(fill_method=None)
    moves.extend((ticker,d.date().isoformat(),float(r)) for d,r in chg[chg.abs()>0.5].items())
pd.DataFrame(coverage).to_csv(logs/"us_health_corrected.csv",index=False)
pd.DataFrame(missing,columns=["ticker","date"]).to_csv(logs/"us_missing_close.csv",index=False)
pd.DataFrame(moves,columns=["ticker","date","return"]).to_csv(logs/"us_moves_over_50pct_corrected.csv",index=False)
c50={r["ticker"] for r in coverage if r["ticker"] in current and r["coverage"]>=.5}
f=lambda t,s,e:f"{t}\t{s.date().isoformat()}\t{e.date().isoformat()}\n"
(provider/"instruments/sp500c50.txt").write_text("".join(f(t,*current[t]) for t in sorted(c50)))
bench=np.fromfile(provider/"features/^gspc/close.day.bin",dtype="<f4")
assert int(bench[0])==0 and len(bench)==len(cal)+1 and np.isfinite(bench[1:]).all()
membership=pd.read_csv(original/"data/us/meta/SP500_history.csv",keep_default_na=False)
cutoff=pd.Timestamp(max(membership.start_date.max(),membership.end_date.max()))
overlap=[]
for row in membership.itertuples(index=False):
    ticker=row.ticker.strip().upper().replace(".","-")
    if ticker not in current:
        continue
    a,b=current[ticker]
    lo=max(a,pd.Timestamp(row.start_date))
    hi=min(b,cutoff,pd.Timestamp(row.end_date) if row.end_date else cutoff)
    if lo<=hi:
        overlap.append((ticker,lo,hi))
out=provider/"instruments/sp500pit_overlap.txt"
out.write_text("".join(f(t,lo,hi) for t,lo,hi in sorted(set(overlap))))
cfg=yaml.safe_load((logs/"baseline_us_benchfix.yaml").read_text())
cfg["segments"]["test"][1]=str(cutoff.date())
cfg["universe"].update({"market":"sp500pit_overlap","pit":False,
                         "note":"partial historical membership, conditioned on presence in the existing current-symbol dataset; not a full PIT baseline"})
(logs/"baseline_us_pit_overlap.yaml").write_text(yaml.safe_dump(cfg))
meta={"member_file":str(out),"symbols":len({t for t,_,_ in overlap}),"intervals":len(set(overlap)),
      "cutoff":str(cutoff.date()),"c50_count":len(c50),"benchmark_missing":0,
      "stock_missing_close":sum(r["missing_close"] for r in coverage if r["ticker"] in current),
      "valid_adjacent_large_returns":len(moves)}
(logs/"us_data_quality_corrected.json").write_text(json.dumps(meta,indent=2)+"\n")
print(json.dumps(meta,indent=2))