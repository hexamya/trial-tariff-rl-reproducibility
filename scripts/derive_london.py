"""Descriptive London decomposition. Work from frozen schedules and saved coefficients only."""
import sys
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path("scripts").resolve()))
import run_revision_london as rl

out = Path("outputs/ee_revised/inputs")
out.mkdir(parents=True,exist_ok=True)
# Run at the root of the upstream reconstruction with archived runs extracted.
def read(path):
    return Path(path).read_bytes()

inputs = rl.ld.LondonInputs.load()
history = pd.read_csv(BytesIO(read("outputs/ee_round2/runs/historical.csv")),index_col=0).values
params = pd.read_csv(BytesIO(read("outputs/ee_revision/parameters.csv")))
pre = inputs.days.period.eq("pre")
matrix = rl.am.aalami_2010(rl.am.categories_by_load(inputs.baseline[pre]))
cross = rl.am.ElasticityMatrix(np.zeros_like(matrix.own),matrix.cross,matrix.categories,rl.tf.PRICE[rl.tf.NORMAL])
models = {r.fraction:rl.MatchedMatrix(cross,r.scale,np.array([r.high,r.low])) for r in params.itertuples()}
stems = {"original B":"outputs/revision/review/london/observed_matched_bands",
         "original M":"outputs/revision/london/observed_matched_matrix",
         "capped B":"outputs/ee_round2/runs/bands","capped M":"outputs/ee_round2/runs/matrix"}
trial_eval = rl.TrialResponse(rl.kernel_arrays())
contrib=[]
mech=[]
days, records = [], []
for name,stem in stems.items():
    for month in sorted(inputs.days.loc[inputs.days.period.eq("trial"),"month"].unique()):
        base = inputs.baseline[inputs.days.month.eq(month)]
        blocks = pd.read_csv(BytesIO(read(stem+"_"+month+".csv"))).values
        data = pd.read_parquet(BytesIO(read(stem+"_"+month+".parquet")))
        actual = data.loc[data.world=="evaluation","daily_peak_cut_pct"].mean()
        projected = data.loc[data.world=="design","daily_peak_cut_pct"].item()
        group = np.select([(blocks==1).any(axis=1)&(blocks==-1).any(axis=1),
                           (blocks==1).any(axis=1),(blocks==-1).any(axis=1)],
                           ["both","high","low"], default="normal")
        values = {}
        for key, model in models.items():
            eff = model.effect(blocks)
            daily = 100*(1-(base*(1+eff/100)).max(axis=1)/base.max(axis=1))
            sales = rl.ld.revenue_ratio(blocks,base,eff)
            values[key] = daily
            if key == (0 if name.endswith("B") else .5):
                np.testing.assert_allclose(daily.mean(),projected,atol=1e-7)
            records.append([name,month,key,daily.mean(),actual,sales,.97-1e-12<=sales<=1.03+1e-12])
        members = data.loc[data.world=="evaluation"].sort_values("member")
        all_eff = np.array([trial_eval.effect(blocks,int(k)) for k in members.member])
        observed_days = 100*(1-(base[None,:,:]*(1+all_eff/100)).max(axis=2)/base.max(axis=1)[None,:])
        np.testing.assert_allclose(observed_days.mean(axis=1),members.daily_peak_cut_pct,rtol=1e-7,atol=1e-7)
        own = values[0 if name.endswith("B") else .5]
        peak_idx=base.argmax(axis=1)
        day=np.arange(len(blocks))
        low_day=group=="low"
        islow=rl.tf.slot_bands(blocks)==-1
        design_eff=models[0 if name.endswith("B") else .5].effect(blocks)
        peak_change=-design_eff[day,peak_idx]
        eval_at_peak=-all_eff[:,day,peak_idx].mean(axis=0)
        post_idx=(base[None,:,:]*(1+all_eff/100)).argmax(axis=2)
        peak_in_low=islow[day,post_idx].mean(axis=0)
        mech.append([name,month,low_day.sum(),(low_day & islow[day,peak_idx]).sum(),
                     (low_day & (~islow[day,peak_idx]) & (peak_change>0)).sum(),
                     peak_change[low_day].sum()/len(day),eval_at_peak[low_day].sum()/len(day),
                     own[low_day].sum()/len(day),observed_days.mean(0)[low_day].sum()/len(day),
                     peak_in_low[low_day].sum()])
        for typ in ["normal","low","high","both"]:
            mask = group==typ
            cuts=observed_days[:,mask].sum(axis=1)/len(mask)
            for member,cut in zip(members.member,cuts):
                contrib.append([name,month,typ,member,own[mask].sum()/len(mask),cut])
            days.append([name,month,typ,mask.sum(),values[0][mask].sum()/len(mask),
                         values[.5][mask].sum()/len(mask)])
p = pd.DataFrame(records,columns=["name","month","fraction","projected","evaluated","ratio","inside"])
p["gap"]=p.projected-p.evaluated
d = pd.DataFrame(days,columns=["name","month","category","count","B","M"])
d["M-B"]=d.M-d.B
overlap=[]
for regime in ('original','capped'):
    grids = [np.vstack([pd.read_csv(BytesIO(read(stems[regime+' '+k]+f'_2013-{month:02d}.csv'))).values
                       for month in range(1,13)]) for k in ('B','M')]
    joint=np.logical_and.reduce([(x==-1).any(axis=1)&~(x==1).any(axis=1) for x in grids])
    overlap.append([regime,joint.sum(),(joint&(grids[0]==grids[1]).all(axis=1)).sum()])
pd.DataFrame(overlap,columns=["regime","shared","identical"]).to_csv(out/"overlap.csv",index=False)
p.to_csv(out/"score.csv",index=False)
pd.DataFrame(contrib,columns=["plan","month","category","member","design","evaluated"]).to_csv(out/"contributions.csv",index=False)
pd.DataFrame(mech,columns=['plan','month','low_days','low_at_base_peak','normal_peak_predicted_cut','design_at_base','trial_at_base','design','trial','trial_peak_on_low_days']).to_csv(out/"peaks.csv",index=False)
