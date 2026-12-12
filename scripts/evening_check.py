"""Exploratory protocol fixed before computing the evening contrasts.
Training split, all eligible controls, tariff days beginning 02:00.
Compare mean kWh per half hour in the entire local 17-20 block.
Use Low-only and inactive days with six unaffected slots, match within
month and weekday/weekend. Weight matches by Low-only counts. Apply
the same assignments to dates 364 days earlier for Jul-Dec.
Report leave-one-month-out ranges as calendar sensitivity.
"""
from pathlib import Path
import pandas as pd
from ttrl.analysis import lcl_did as did
from ttrl.data import lcl_meters as lm

out = Path("outputs/ee_revised/inputs")
out.mkdir(parents=True, exist_ok=True)
cal = did.calendar("2012-07-01 00:30", "2014-02-28 00:00")
cal["day"] = (cal.ts_local - pd.Timedelta(hours=2)).dt.normalize()
cal["unaffected"] = did.event_design(cal).drop(columns=["trial","post"]).sum(axis=1).eq(0)
cal["evening"] = cal.hh.between(34,39)
trial = cal[cal.day.dt.year.eq(2013)]
flags = pd.crosstab(trial.day, trial.band)
eligible = trial[trial.evening].groupby("day").unaffected.sum().eq(6)
d = flags.loc[eligible & flags.High.eq(0)].copy()
d["low"] = d.Low.gt(0)
d["month"] = d.index.month
d["weekend"] = d.index.weekday >= 5
train = pd.read_csv("data/processed/lcl_split.csv").query("split == 'train'")[["hh_id"]]
con = lm.connect()
con.register("train", train)
con.register("calendar_slots",cal[["ts_label","period","day","evening"]])
panel = did.PANEL_PATH.as_posix()
counts = cal.period.value_counts()
con.execute(f"""
CREATE TEMP TABLE selected AS
SELECT m.hh_id, any_value(m.tou) AS tou
FROM read_parquet('{panel}') m JOIN train USING(hh_id) JOIN calendar_slots c USING(ts_label)
WHERE m.kwh IS NOT NULL GROUP BY m.hh_id
HAVING count(*) FILTER(WHERE period='pre') >= {0.8*counts['pre']}
AND count(*) FILTER(WHERE period='trial') >= {0.9*counts['trial']}
""")
sizes = dict(con.execute("SELECT tou,count(*) FROM selected GROUP BY tou").fetchall())
assert sizes == {True:710, False:2768}, sizes
ev = con.execute(f"""
SELECT c.day, c.ts_label, s.tou, avg(m.kwh) AS energy
FROM read_parquet('{panel}') m JOIN selected s USING(hh_id) JOIN calendar_slots c USING(ts_label)
WHERE c.evening GROUP BY c.day,c.ts_label,s.tou
""").df().pivot(index=["day","ts_label"],columns="tou",values="energy")
con.close()
gap = (ev[True]-ev[False]).groupby("day").mean()
d["trial"] = gap.reindex(d.index).values
d["placebo"] = gap.reindex(d.index-pd.Timedelta(days=364)).values
d.loc[d.month<7,"placebo"] = float("nan")
assert d.trial.notna().all() and d.loc[d.month>=7,"placebo"].notna().all()
summary = d.groupby(["month","weekend","low"]).agg(n=("trial","size"),trial=("trial","mean"),placebo=("placebo","mean"))
print(summary.groupby("low").n.sum(),sizes)
summary.to_csv(out/"evenings.csv")

