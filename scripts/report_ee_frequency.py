"""Reproduce London exposure, paired uncertainty and settlement tables from saved records."""
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from report_tariff_economics import intervals, pair

ROOT = Path(__file__).resolve().parents[1] / "outputs"
HERE = ROOT / "ee_round2"
RUNS = HERE / "runs"
TABLES = HERE / "tables"
MONTHS = [f"2013-{i:02}" for i in range(1,13)]
KEY = ["month","member"]


def fmt(x, places=3):
    return f"{x:.{places}f}".replace("-", "−")


def span(low, high):
    return f"{fmt(low)} to {fmt(high)}"


def write(number, head, rows):
    result = pd.DataFrame(rows, columns=head)
    print(result.to_string(index=False).replace("−","-"))
    result.to_csv(TABLES/f"Table_S{number}.csv", index=False, lineterminator="\n")


def plot_contrasts(pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42})
    fig, axes = plt.subplots(1,2, figsize=(6.3,3.2))
    fig.subplots_adjust(left=.115,right=.975,bottom=.28,top=.78,wspace=.18)
    titles = [("Evaluated peak cut","Matrix minus bands"),("Appraisal gap","Matrix minus bands")]
    colors = ["#185477","#ab4926"]
    for j, ax in enumerate(axes):
        ax.set(xlim=[(-1.03,.48),(-.28,2.51)][j],ylim=(4.53,.47),yticks=[1,2,3,4],
               xticks=[[-.8,-.4,0,.4],[0,.5,1,1.5,2,2.5]][j])
        ax.set_title(titles[j][0],fontsize=10,weight="bold",pad=21)
        ax.text(.5,1.055,titles[j][1],ha="center",transform=ax.transAxes,color="#344657")
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#8e979b")
        ax.tick_params(axis="both",length=0,pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce3e6",lw=.55)
        ax.axvline(0,color="#495565",lw=.95)
        for k in (1,2,3,4):
            for i, values in enumerate(pairs):
                beta=values[j] if j else -values[j]
                low,high=block_span(beta,k)
                y=k+[-.145,.145][i]
                ax.hlines(y,low,high,color=colors[i],lw=1.6)
                ax.plot(beta.mean(),y,marker=["o","s"][i],ms=4.6,color=colors[i])
    axes[0].set_ylabel("Months per block",labelpad=7)
    axes[1].tick_params(labelleft=False)
    fig.supxlabel("Difference in percentage points",fontsize=8.7,y=.116)
    handles = [Line2D([],[],lw=1.6,marker=m,ms=4.6,color=c,label=l) for m,c,l in zip(
        ["o","s"],colors,["Original observed menu","Monthly active-day cap"])]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,fontsize=8.5)
    for ext in ("png","pdf"):
        fig.savefig(HERE/("Figure_3."+ext),dpi=600,facecolor="white")
    plt.close(fig)


def block_span(series, length):
    x = series.unstack("member").sort_index().sort_index(axis=1).to_numpy()
    assert x.shape == (12,50) and np.isfinite(x).all() and 12 % length == 0
    rng = np.random.default_rng(20261124)
    start = rng.integers(0,12,(10000,12//length))
    ids = ((start[:,:,None] + np.arange(length)) % 12).reshape(10000,12)
    member = rng.integers(0,50,(10000,1))
    return np.quantile(x[ids,member].mean(axis=1), [.025,.975])


def exposure(days, historical):
    dates = historical.index
    assert days.shape == historical.shape == (365,8)
    assert np.isin(days, [-1,0,1]).all()
    active = days.any(axis=1)
    windows = np.convolve(active.astype(int),np.ones(7,dtype=int),"valid")
    runs = [sum(1 for _ in rows) for m in range(1,13)
            for flag,rows in groupby(active[dates.month == m]) if flag]
    patterns = list(map(tuple,historical.to_numpy()))
    matches = []
    for n in (1,2,3):
        known = set(zip(*(patterns[j:] for j in range(n))))
        eligible = [i for i in range(366-n) if dates[i].month == dates[i+n-1].month]
        matches.append(sum(tuple(map(tuple,days[i:i+n])) in known for i in eligible))
    return [active.sum(),max(runs),int((windows[dates.month[:-6]==dates.month[6:]]==7).sum()),
            3*(days==1).sum(),3*(days==-1).sum(),*matches,
            repeated_matches(days,historical,2),repeated_matches(days,historical,2,coarse=True),
            repeated_matches(days,historical,3)]


def repeated_matches(days, historical, width, *, coarse=False):
    """Search the full trial for within-month windows with at least two active days."""
    def keys(grid):
        if coarse:
            return list(zip((grid == 1).any(axis=1), (grid == -1).any(axis=1)))
        return list(map(tuple, grid))

    reference = keys(historical.to_numpy())
    observed = {tuple(reference[i:i+width]) for i in range(len(reference)-width+1)}
    schedule = keys(days)
    active = days.any(axis=1)
    month = historical.index.to_period("M")
    windows = [tuple(schedule[i:i+width]) for i in range(len(schedule)-width+1)
               if month[i] == month[i+width-1] and active[i:i+width].sum() >= 2]
    return f"{sum(w in observed for w in windows)}/{len(windows)}"


def settlement_contrasts(bands, matrix):
    """Pair before sampling. Include compliant episodes in mean shortfall."""
    def measures(frame):
        deficit = .97 - frame.revenue_ratio
        return 100 * (deficit > 1e-12), 100 * deficit.clip(lower=0)

    b, m = measures(bands), measures(matrix)
    rows = []
    for label, x, y in zip(["Incidence", "Mean shortfall"], m, b, strict=True):
        change = pair(x, y)
        rows.append([label, fmt(change.mean()), *[span(*block_span(change,k)) for k in range(1,5)]])
    return rows


def load(stem):
    paths = [stem.parent/(stem.name+"_"+m) for m in MONTHS]
    records = pd.concat([pd.read_parquet(p.with_suffix(".parquet")) for p in paths])
    design = records.loc[records.world=="design"].set_index("month").sort_index()
    replay = records.loc[records.world=="evaluation"].set_index(KEY).sort_index()
    assert list(design.index)==MONTHS and len(replay)==600 and replay.index.is_unique
    assert not records.invalid_days.any()
    assert not design.violated.any()
    assert not replay.cost_bill_segment.gt(1e-12).any()
    peak = replay.daily_peak_cut_pct
    gap = (-peak).add(design.daily_peak_cut_pct,level="month")
    return design, replay, peak, gap


def paired(b,m):
    return pair(b[2],m[2]),pair(m[3],b[3])


def report():
    TABLES.mkdir(exist_ok=True,parents=True)
    h = pd.read_csv(RUNS/"historical.csv",index_col=0,parse_dates=True)
    assert h.index.equals(pd.date_range("2013-01-01","2013-12-31"))
    status = pd.concat([pd.read_csv(p) for p in sorted(RUNS.glob("status_*.csv"))])
    assert len(status)==24 and not status.duplicated(["month","model"]).any()
    assert status.status.eq(0).all() and status.mip_gap.le(.001).all()
    print("Solver maximum gap (%)",100*status.mip_gap.max())
    status.to_csv(HERE/"solver.csv",index=False)
    names = ["Bands","Matrix","Capped bands","Capped matrix"]
    stems = [ROOT/"revision/review/london/observed_matched_bands",
             ROOT/"revision/london/observed_matched_matrix",RUNS/"bands",RUNS/"matrix"]
    panels = [load(p) for p in stems]
    exp = [exposure(h.to_numpy(),h)]
    outcome, revenue, monthly = [],[],[]
    for label, stem, (d,e,peak,gap) in zip(names, stems, panels, strict=True):
        schedules = []
        for m in MONTHS:
            days = pd.read_csv(stem.parent/f"{stem.name}_{m}.csv").to_numpy()
            limit = h.loc[m].ne(0).any(axis=1).sum()
            used = int(days.any(axis=1).sum())
            assert len(days)==len(h.loc[m])
            if stem.parent==RUNS:
                row = status[(status.model==stem.name) & (status.month==m)].iloc[0]
                assert used==row.used and used<=limit==row.limit
                np.testing.assert_allclose(row.objective/len(days),d.loc[m,"daily_peak_cut_pct"],atol=1e-6)
            monthly.append(dict(plan=label,month=m,historical=limit,used=used,
                                projection=d.loc[m,"daily_peak_cut_pct"],evaluation=peak.loc[m].mean(),
                                revenue_design=d.loc[m,"revenue_ratio"],revenue_eval=e.loc[m].revenue_ratio.mean(),
                                below=(e.loc[m].revenue_ratio<.97-1e-12).sum(),above=(e.loc[m].revenue_ratio>1.03+1e-12).sum()))
            schedules.append(days)
        exp.append(exposure(np.vstack(schedules),h))
        assert exp[-1][5]==365
        below = int((e.revenue_ratio<.97-1e-12).sum())
        above = int((e.revenue_ratio>1.03+1e-12).sum())
        assert below+above==e.violated.sum()
        outcome.append([label,fmt(d.daily_peak_cut_pct.mean()),fmt(peak.mean()),fmt(gap.mean()),
                        below,above,fmt(100*e.violated.mean(),1)])
        revenue.append([label,fmt(100*(d.revenue_ratio.mean()-.97)),
                        fmt(100*(d.revenue_ratio.mean()-e.revenue_ratio.mean())),
                        fmt(100*e.revenue_ratio.mean()),fmt(100*e.cost_revenue.mean())])
    pd.DataFrame(monthly).to_csv(HERE/"monthly.csv",index=False)
    write(20,["Exposure","Trial",*names],[[k,*v] for k,v in zip(
        ["Active days","Longest run (days)","All-active weeks","High hours","Low hours","Day matches",
         "Pair matches","Triple matches","Active pairs, exact","Active pairs, bands only",
         "Triples, ≥2 active days"],zip(*exp),strict=True)])
    write(21,["Plan","Design (%)","Evaluated (%)","Gap (pp)","Below","Above","Breach (%)"], outcome)
    blocks = []
    first,second = paired(*panels[:2]),paired(*panels[2:])
    plot_contrasts((first,second))
    for title,(cut,gap) in [("Original",first),("Capped",second)]:
        print(title,"quarters",cut.groupby(level=0).mean().to_numpy().reshape(4,3).mean(axis=1))
        print(title,"positive months",intervals(cut)["positive_month_means"])
        for k in (1,2,3,4):
            blocks.append([title,k,fmt(cut.mean()),span(*block_span(cut,k)),fmt(gap.mean()),span(*block_span(gap,k))])
    write(22,["Design","Months per block","Cut (pp)","Cut interval","Gap (pp)","Gap interval"],blocks)
    for label, original, capped in zip(["cut","gap"],first,second,strict=True):
        change = pair(capped, original)
        print("Capped minus original",label,change.mean(),[block_span(change,k) for k in (1,2,3,4)])
    rows = []
    for pct,scale in zip([25,50,75,95],pd.read_csv(ROOT/"ee_revision/parameters.csv").scale.iloc[1:],strict=True):
        m = panels[1] if pct==50 else load(ROOT/f"ee_revision/observed_scale{pct}")
        cut,gap = paired(panels[0],m)
        rows.append([fmt(scale,4),fmt(cut.mean()),span(*block_span(cut,1)),fmt(gap.mean()),span(*block_span(gap,1))])
    write(23,["Scale","Cut (pp)","Cut interval","Gap (pp)","Gap interval"],rows)
    write(24,["Plan","Design margin (pp)","Overprediction (pp)","Evaluated ratio (%)","Mean excess (pp)"],revenue)
    write(25,["Measure","Mean (pp)","1 month","2 months","3 months","4 months"],
          settlement_contrasts(panels[2][1],panels[3][1]))
    bills = pd.read_csv(ROOT/"energy_economics/tables/Table_S16.csv",dtype=str)
    extra_bills = []
    for label, (_,e,_,_) in zip(names[2:],panels[2:],strict=True):
        metrics = [(e.cost_revenue>1e-12).mean(), (e.cost_bill_segment>1e-12).mean(),
                   e.bill_p95.mean(),e.bill_cvar95.mean(),e.bill_cvar95_nonresponding.mean()]
        extra_bills.append([label,*[fmt(100*v,1) for v in metrics]])
    write(16,bills.columns.tolist(),bills.values.tolist()+extra_bills)
    for b,m in (panels[:2], panels[2:]):
        print(pd.crosstab(b[1].violated.rename("bands"),m[1].violated.rename("matrix")))
    fixed = pd.read_csv(ROOT/"ee_revision/fixed.csv")
    print("Cross-scored months in band", fixed.assign(ok=fixed.revenue.between(.97-1e-12,1.03+1e-12))
          .groupby(["fraction","schedule"]).ok.sum().unstack())
    base = pd.read_csv(ROOT/"energy_economics/tables/Table_S15.csv",dtype=str)
    extra = []
    diff = pd.read_csv(ROOT/"ee_revision/cut_differences.csv").set_index("menu")
    for key,label in [("full","Full"),("observed_","Observed")]:
        r = diff.loc[key]
        extra.append([label+" cut","percentage points",fmt(r["mean"]),span(r.month_low,r.month_high),
                      span(r.joint_low,r.joint_high)])
    np.testing.assert_allclose(diff.loc["observed_","mean"],first[0].mean())
    body = base.values.tolist()
    body[0][0], body[1][0] = "Full gap","Observed gap"
    write(15,base.columns.tolist(),body[:2]+extra+body[2:])


if __name__=="__main__":
    report()
