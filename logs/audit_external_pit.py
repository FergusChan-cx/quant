import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
root=Path.cwd()
ext=root/"data/us/pit_external"
rel=json.loads((ext/"release.json").read_text())
assets={a["name"]:a for a in rel["assets"]}
for n in ("prices.parquet","membership_intervals.parquet"):
    with (ext/n).open("rb") as handle:
        h=hashlib.sha256()
        for chunk in iter(lambda:handle.read(1<<20),b""):h.update(chunk)
    actual=h.hexdigest()
    expect=assets.get(n,{}).get("digest")
    if expect and expect!="sha256:"+actual:raise ValueError("Digest mismatch "+n)
    print(n,actual,expect,flush=True)
print("audit_assets",[n for n in assets if n in {"no_trade_days.csv","exit_gaps.csv","renames.csv","membership_intervals.parquet"}],flush=True)
m=pd.read_parquet(ext/"membership_intervals.parquet")
p=pd.read_parquet(ext/"prices.parquet",filters=[("date",">=",pd.Timestamp("2005-01-01")),("date","<=",pd.Timestamp("2026-10-30"))])
p["date"]=pd.to_datetime(p.date).dt.normalize()
p["ticker"]=p.ticker.str.upper()
m["ticker"]=m.ticker.str.upper()
p=p.sort_values(["ticker","date"])
counts={}
counts["duplicates_prices"]=int(p.duplicated(["ticker","date"]).sum())
counts["duplicates_membership"]=int(m.duplicated().sum())
counts["metadata"]={"published_at":rel.get("published_at"),"updated_at":rel.get("updated_at"),"tag":rel.get("tag_name")}
counts["prices"]={"dates":[str(p.date.min().date()),str(p.date.max().date())],"rows":len(p),"symbols":p.ticker.nunique(),
                  "source":p.source.value_counts(dropna=False).to_dict()}
counts["membership"]={"symbols":m.ticker.nunique(),"dates":[str(m.start.min().date()),str(m.start.max().date())],
                      "last_finite_end":str(m.end.max().date()),"open_intervals":int(m.end.isna().sum())}
calendar=pd.DatetimeIndex((root/"data/us/qlib_bin/calendars/day.txt").read_text().split())
checks={}
daily_symbol_counts={d:set() for d in calendar[calendar>=pd.Timestamp("2010-01-01")]}
active_symbol_counts={d:set() for d in daily_symbol_counts}
usable=(p[["open","high","low","close","adj_close"]].gt(0)&np.isfinite(p[["open","high","low","close","adj_close"]])).all(axis=1)&np.isfinite(p["volume"])&(p["volume"]>0)&~p["source"].fillna("").str.contains("carried",case=False)
p["eligible"]=usable
series={ticker:pd.DatetimeIndex(v.date[v.eligible]) for ticker,v in p.groupby("ticker",sort=False)}
targeted=m[m.end.isna()|(m.end>pd.Timestamp("2010-01-01"))]
for a in targeted.itertuples():
    c=calendar[(calendar>=max(a.start,pd.Timestamp("2010-01-01"))) & (calendar<a.end if pd.notna(a.end) else True)]
    eligible=series.get(a.ticker,pd.DatetimeIndex([]))
    for d in c:daily_symbol_counts[d].add(a.ticker)
    for d in c.intersection(eligible):active_symbol_counts[d].add(a.ticker)
for d in ("2010-01-04","2019-01-02","2021-01-04","2026-08-18","2026-10-30"):
    k=pd.Timestamp(d)
    checks[d]={"members":len(daily_symbol_counts[k]),"usable":len(active_symbol_counts[k]),"missing":sorted(daily_symbol_counts[k]-active_symbol_counts[k])[:30]}
ratio=pd.Series({d:len(active_symbol_counts[d])/len(names) for d,names in daily_symbol_counts.items() if names})
counts["checkpoints"]=checks
counts["coverage"]={f"{k}_{j}":float(v) for k,s in (("2010_2026",ratio),("test",ratio.loc["2021-01-01":])) for j,v in (("p0",s.min()),("p50",s.median()),("p100",s.max()))}
counts["missing_symbols_entirely"]=sorted(set(targeted.ticker)-set(p.ticker))
current={l.split()[0] for l in (root/"data/us/qlib_bin/instruments/sp500.txt").read_text().splitlines() if l.strip()}
counts["current_matches"]={"symbols":len(set(p.ticker)&current),"unmatched":sorted(current-set(p.ticker))}
(root/"logs/us_external_pit_audit.json").write_text(json.dumps(counts,indent=2,default=str))
print(json.dumps(counts,indent=2,default=str))