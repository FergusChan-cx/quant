from pathlib import Path
import hashlib,json,re,shutil
import numpy as np
import pandas as pd
import yaml

root=Path.cwd()
src=root/"data/us/pit_external"
dest=root/"data/us/qlib_bin_external"
bench=root/"data/us/qlib_bin_benchfix"
logs=root/"logs"
assets={a["name"]:a["digest"] for a in json.loads((src/"release.json").read_text())["assets"]}
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
names=("prices.parquet","membership_intervals.parquet","no_trade_days.csv","exit_gaps.csv","renames.csv")
digests={name:sha(src/name) for name in names}
for name,digest in digests.items():
    if assets.get(name)!="sha256:"+digest:raise ValueError("Release asset mismatch "+name)

dest.mkdir(exist_ok=True)
shutil.copytree(bench/"calendars",dest/"calendars",dirs_exist_ok=True)
features=dest/"features"
features.mkdir(exist_ok=True)
inst=dest/"instruments"
inst.mkdir(exist_ok=True)
calendar=pd.DatetimeIndex((dest/"calendars/day.txt").read_text().split())
m=pd.read_parquet(src/"membership_intervals.parquet")
m["ticker"]=m.ticker.str.upper()
m=m[m.end.isna()|(m.end>pd.Timestamp("2010-01-01"))]
m=m[m.start<=calendar[-1]]
current={l.split()[0] for l in (bench/"instruments/sp500.txt").read_text().splitlines() if l.strip()}
tickers=set(m.ticker)|current
if not all(re.fullmatch(r"[A-Z0-9._-]+",ticker) for ticker in tickers):raise ValueError("Unexpected instrument code")
p=pd.read_parquet(src/"prices.parquet",filters=[("date",">=",calendar[0]),("date","<=",calendar[-1])])
p["ticker"]=p.ticker.str.upper()
p=p[p.ticker.isin(tickers)&p.date.isin(calendar)].copy()
if p.duplicated(["ticker","date"]).any():raise ValueError("Duplicate symbol/date")
no_trade=pd.read_csv(src/"no_trade_days.csv",parse_dates=["date"])
invalid=pd.MultiIndex.from_frame(no_trade[["ticker","date"]])
p["no_trade"]=pd.MultiIndex.from_frame(p[["ticker","date"]]).isin(invalid)
calendar_idx=pd.Series(np.arange(len(calendar)),index=calendar)
avail={}
stats=[]
for ticker, group in p.groupby("ticker",sort=True):
    group=group.set_index("date").sort_index()
    valid=(group[["close","adj_close","volume"]].gt(0)&np.isfinite(group[["close","adj_close","volume"]])).all(axis=1)&~group["no_trade"]
    if not valid.any(): continue
    first,last=group.index[valid][[0,-1]]
    begin=int(calendar_idx[first]);end=int(calendar_idx[last])
    mask=valid.reindex(calendar[begin:end+1],fill_value=False)
    group=group.reindex(mask.index)
    divisor=float(group.loc[first,"adj_close"])
    factor=(group["adj_close"]/group["close"]).where(mask)
    field_data={k:group[k].where(group[k]>0)*factor/divisor for k in ("open","high","low","close")}
    field_data["volume"]=group["volume"].where(mask)/factor*divisor
    field_data["factor"]=factor/divisor
    field_data["change"]=field_data["close"].pct_change(fill_method=None)
    out=features/ticker.lower()
    out.mkdir(exist_ok=True)
    for k,v in field_data.items():
        a=np.r_[begin,v.to_numpy()].astype("<f4")
        a.tofile(out/(k+".day.bin"))
    avail[ticker]=(first,last)
    stats.append((ticker,str(first.date()),str(last.date()),int(mask.sum()),int((~mask).sum())))
if current-set(avail):raise ValueError(f"Missing current symbols: {current-set(avail)}")
pit_rows=[]
missing_training=[]; missing_test=[]
for row in m.itertuples(index=False):
    if row.ticker not in avail:
        record={"ticker":row.ticker,"start":str(row.start.date()),"end":str(row.end.date()) if pd.notna(row.end) else None}
        if pd.isna(row.end) or row.end>pd.Timestamp("2021-01-01"):
            missing_test.append(record)
        else:
            missing_training.append(record)
        continue
    first,last=avail[row.ticker]
    lo=max(first,row.start)
    hi=min(last,calendar[-1] if pd.isna(row.end) else calendar[calendar.searchsorted(row.end,side="left")-1])
    if lo<=hi:pit_rows.append((row.ticker,lo,hi))
if missing_test:raise ValueError("Unusable entire test-period members: "+str(missing_test))
if not pit_rows or len({t for t,_,_ in pit_rows})<=len(current):
    raise ValueError("Membership conversion lost former constituents")
for sym in ("^GSPC","^NDX","^DJI"):
    d=features/sym.lower()
    if not d.exists():d.symlink_to(bench/"features"/sym.lower(),target_is_directory=True)
def save(name,rows):
    (inst/(name+".txt")).write_text("".join(f"{t}\t{a.date()}\t{b.date()}\n" for t,a,b in sorted(set(rows))))
save("all",[(t,*span) for t,span in avail.items()]+[(s,calendar[0],calendar[-1]) for s in ("^GSPC","^NDX","^DJI")])
save("sp500current_external",[(t,*avail[t]) for t in current])
save("sp500pit_external",pit_rows)
quality=pd.DataFrame(stats,columns=["ticker","first_trade","last_trade","valid_slots","nontrade_slots"])
quality.to_csv(logs/"external_ohlcv_coverage.csv",index=False)
manifest={"inputs":digests,"benchmark_sha256":sha(bench/"features/^gspc/close.day.bin"),
          "symbols":len(avail),"historical_symbols":len({t for t,_,_ in pit_rows}),"current_symbols":len(current),
          "membership_intervals":len(set(pit_rows)),"nontrade_rows_masked":int(p.no_trade.sum()),
          "omitted_training_intervals_without_tradable_bars":missing_training,
          "price_adjustment":"OHLC and volume on Qlib first-adjusted-close scale; no-trade/zero volume dates masked",
          "membership_end":"source end exclusive mapped to last strictly earlier trading session"}
fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
manifest["data_sha256"]=fingerprint
(logs/"external_pit_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest))
for market,pit in (("sp500pit_external",True),("sp500current_external",False)):
    cfg=yaml.safe_load((logs/"baseline_us_benchfix.yaml").read_text())
    cfg["qlib"]["provider_uri"]=str(dest)
    cfg["universe"].update({"market":market,"pit":pit,"note":"pinned external source for matched PIT comparison"})
    cfg["data_fingerprint"]=fingerprint
    (logs/(market+".yaml")).write_text(yaml.safe_dump(cfg))
