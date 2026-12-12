"""Additional Energy Economics tables from archived episodes and London diagnostics."""
import numpy as np
import pandas as pd
from report_tariff_economics import ROOT, KEY, intervals, london_data, ercot_monthly_plan

OUT = ROOT / "outputs/ee_revision"
TABLES = OUT / "tables"


def save(label, head, rows):
    pd.DataFrame(rows, columns=head).to_csv(TABLES/f"Table_S{label}.csv",index=False)


def episodes(name):
    if name.startswith("observed_scale"):
        files = sorted(OUT.glob(name+"_2013-*.parquet"))
        assert len(files)==12
        return pd.concat([pd.read_parquet(f) for f in files])
    return london_data(ROOT,name)


def pair_stats():
    diffs, settlement, weeks = [], [], []
    for prefix in ["observed_", ""]:
        plans = []
        for name in ("matched_bands","matched_matrix"):
            df = episodes(prefix+name)
            e = df[df.world.eq("evaluation")].set_index(KEY).sort_index()
            assert len(e)==600 and e.index.is_unique
            plans.append(e)
            if prefix:
                settlement.append(("London, "+name.split("_")[1],e))
            folder = ROOT / "outputs/revision" / ("review/london" if prefix+name=="observed_matched_bands" else "london")
            daily = pd.concat([pd.read_csv(p) for p in sorted(folder.glob(prefix+name+"_2013-*.csv"))])
            daily.index = pd.date_range("2013-01-01","2013-12-31")
            both = daily.eq(1).any(axis=1)&daily.eq(-1).any(axis=1)
            for week, count in both.groupby(daily.index.to_period("W-SUN")).sum().items():
                weeks.append(dict(design=prefix+name,week=str(week),double_days=count))
            if prefix and name=="matched_bands":
                d = df[df.world=="design"]
                assert len(d)==12 and d.solver_status.eq(0).all()
                schedule=pd.read_csv(ROOT/"outputs/revision/london/schedule_support.csv", index_col="response")
                schedule.loc["observed_matched_bands"] = [
                    len(d),d.objective.notna().sum(),d.solver_status.eq(2).sum(),d.solver_status.eq(1).sum(),
                    d.mip_gap.max()*100,d["historical active-day patterns"].sum()/d["active days"].sum()*100,
                    d["historical event cells"].sum()/d.events.sum()*100,d["long high events"].sum()]
                schedule=schedule.loc[["aalami","matched_bands","matched_matrix","observed_aalami",
                                       "observed_matched_bands","observed_matched_matrix","power_matrix","robust_matched"]]
                from export_tariff_tables import load, supplement_tables
                original=load()
                original["schedule"]=schedule
                supplement_tables(original)[1].to_csv(TABLES/"Table_S2.csv",index=False,lineterminator="\n")
        x,y=plans
        assert x.index.equals(y.index)
        print(prefix, "compliant", (~x.violated & ~y.violated).groupby(level=0).sum().tolist())
        diffs.append(dict(menu=prefix or "full",**intervals(x.daily_peak_cut_pct-y.daily_peak_cut_pct)))
    pd.DataFrame(diffs).to_csv(OUT/"cut_differences.csv", index=False)
    w=pd.DataFrame(weeks)
    print(w[w.double_days>2])
    w.to_csv(OUT/"weeks.csv",index=False)
    a,b=[ercot_monthly_plan(ROOT,k) for k in ("mip_A","mip_B")]
    assert a.index.equals(b.index)
    settlement += [("ERCOT, trial",a),("ERCOT, imported",b)]
    rows=[]
    for label,f in settlement:
        r=f.revenue_ratio
        loss=(abs(r-1)-.03).clip(lower=0)
        np.testing.assert_allclose(loss,f.cost_revenue,atol=1e-10)
        rows.append([label,(r < .97-1e-12).sum(),(r>1.03+1e-12).sum(),f"{100*loss.mean():.3f}",f"{100*loss.max():.3f}"])
    save(17,["Monthly plan","Below floor","Above ceiling","Mean excess (pp)","Max. excess (pp)"],rows)
    cap=(b.capacity_cost-a.capacity_cost).groupby(level=0).mean()
    print("Jul/Aug capacity share",cap.loc[["2024-07","2024-08"]].sum()/cap.sum())
    for k in ["s4_fuel","total_cost"]:
        s=(b[k]-a[k])/1e6
        print(k, "fixed calendar",s.groupby(level=1).mean().quantile([.025,.975]).tolist(),"joint", intervals(s))


def event_scores():
    e=pd.read_csv(OUT/"event_scores.csv",parse_dates=["start"])
    e=e[e.fraction.eq(.5)]
    assert len(e)==161 and e.event.is_unique
    exact=e[e.exact]
    groups=[("All events", e), ("High", e[e.band=="High"]), ("Low",e[e.band=="Low"]),
            ("Evening High",e[(e.band=="High") & e.start.dt.hour.isin([17,20])]),("Grid agreement",exact)]
    rows=[]
    for label,g in groups:
        rows.append([label,len(g),*[f"{np.sqrt(((g[col]-g.observed)**2).mean()):.2f}" for col in ("kernel","bands","matrix")]])
    save(18,["Event group","Events","Trial fit","Bands","Matrix"],rows)


def scale_table():
    params=pd.read_csv(OUT/"parameters.csv")
    fixed=pd.read_csv(OUT/"fixed.csv").groupby(["fraction","schedule"]).cut.mean()
    rows=[]
    for p in params.itertuples():
        k=int(100*p.fraction)
        suffix={0:"matched_bands",50:"matched_matrix"}.get(k,f"scale{k}")
        d=episodes("observed_"+suffix)
        design=d[d.world=="design"]
        e=d[d.world=="evaluation"]
        assert len(design)==12 and design.objective.notna().all() and len(e)==600
        assert e.groupby("month").size().eq(50).all()
        projected=design.daily_peak_cut_pct.mean()
        evaluated=e.daily_peak_cut_pct.mean()
        print(suffix,design.solver_status.value_counts().to_dict(),"max gap %",100*design.mip_gap.max())
        rows.append([f"{p.scale:.4f}",f"{fixed[p.fraction,'bands']:.2f}",f"{fixed[p.fraction,'matrix']:.2f}",
                     f"{projected:.2f}",f"{evaluated:.2f}",f"{projected-evaluated:.2f}",f"{100*e.cost_revenue.gt(1e-12).mean():.1f}"])
    save(19,["Scale","Fixed B (%)","Fixed M (%)","Design (%)","Evaluated (%)","Gap (pp)","Revenue breach (%)"],rows)


if __name__=="__main__":
    TABLES.mkdir(parents=True,exist_ok=True)
    pair_stats()
    event_scores()
    scale_table()
