"""Paired tariff appraisals and figures for Energy Economics, using recorded outcomes."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BLUE, RUST, GREEN, GRAY = "#174967", "#A64B2B", "#327266", "#526572"
KEY = ["month", "member"]


def pair(left, right):
    if not left.index.equals(right.index) or left.index.has_duplicates:
        raise ValueError("The policies must share unique month and response-member keys.")
    return left - right


def intervals(series):
    panel = series.unstack("member").sort_index().sort_index(axis=1)
    if panel.shape != (12, 50) or not np.isfinite(panel.to_numpy()).all():
        raise ValueError("Expected twelve months and fifty complete evaluation members.")
    a = panel.to_numpy()
    rng = np.random.default_rng(20261124)
    months = rng.integers(0, 12, size=(10_000, 12))
    member = rng.integers(0, 50, size=(len(months), 1))
    month_interval = np.quantile(a.mean(axis=1)[months].mean(axis=1), [.025, .975])
    joint_interval = np.quantile(a[months, member].mean(axis=1), [.025, .975])
    return dict(mean=a.mean(), month_low=month_interval[0], month_high=month_interval[1],
                joint_low=joint_interval[0], joint_high=joint_interval[1],
                positive_month_means=int((a.mean(axis=1) > 0).sum()),
                positive_member_means=int((a.mean(axis=0) > 0).sum()))


def london_data(root, name):
    folder = root / "outputs/revision/london"
    if name == "observed_matched_bands":
        folder = root / "outputs/revision/review/london"
    files = sorted(folder.glob(f"{name}_2013-*.parquet"))
    if len(files) != 12:
        raise ValueError(f"Missing monthly files for {name}")
    return pd.concat([pd.read_parquet(file) for file in files])


def london_gap(data):
    projected = data.loc[data.world.eq("design")].groupby("month").daily_peak_cut_pct.mean()
    evaluated = data.loc[data.world.eq("evaluation")].set_index(KEY).daily_peak_cut_pct.sort_index()
    return (-evaluated).add(projected, level="month")


def ercot_monthly_plan(root, name):
    frame = pd.read_parquet(root / f"outputs/test2024/{name}.parquet")
    data = frame.loc[frame.world.eq("realised") & frame.m.eq(1)].set_index(KEY).sort_index()
    if data.index.has_duplicates:
        raise ValueError(f"Duplicate recorded evaluations for {name}")
    if not np.allclose(-data.reward, data.fuel_cost + data.co2_cost + data.capacity_cost):
        raise ValueError("The cost components must sum to the negative of the reward.")
    return data.assign(total_cost=-data.reward)


def paired_tables(root, out):
    contrasts = []
    incidence = []
    for prefix, label in [("", "London full menu"), ("observed_", "London observed patterns")]:
        gaps = {}
        for model in ("matched_bands", "matched_matrix"):
            recorded = london_data(root, prefix + model)
            gaps[model] = london_gap(recorded)
            episodes = recorded.loc[recorded.world.eq("evaluation")].set_index(KEY).sort_index()
            incidence.append(dict(menu=label, model=model, episodes=len(episodes),
                                  any_breach=100*episodes.violated.mean(),
                                  revenue_breach=100*episodes.cost_revenue.gt(1e-12).mean(),
                                  segment_breach=100*episodes.cost_bill_segment.gt(1e-12).mean(),
                                  individual_p95=100*episodes.bill_p95.mean(),
                                  upper_tail=100*episodes.bill_cvar95.mean(),
                                  upper_tail_no_response=100*episodes.bill_cvar95_nonresponding.mean()))
        delta = pair(gaps["matched_matrix"], gaps["matched_bands"])
        contrasts.append(dict(comparison=label, unit="percentage points", **intervals(delta)))

    trial = ercot_monthly_plan(root, "mip_A")
    imported = ercot_monthly_plan(root, "mip_B")
    fuel = pair(imported.s4_fuel, trial.s4_fuel) / 1e6
    contrasts.append(dict(comparison="ERCOT full-fleet fuel", unit="million MMBtu/month", **intervals(fuel)))
    costs = []
    for col, label in [("fuel_cost", "Fuel"), ("co2_cost", "Carbon"), ("capacity_cost", "Peak capacity"),
                       ("total_cost", "Total valued cost")]:
        delta = pair(imported[col], trial[col]) / 1e6
        costs.append(dict(component=label, trial=trial[col].mean()/1e6, imported=imported[col].mean()/1e6,
                          **intervals(delta)))
    contrasts.append(dict(comparison="ERCOT total valued cost", unit="million 2024 USD/month",
                          **intervals(pair(imported.total_cost, trial.total_cost) / 1e6)))
    costs = pd.DataFrame(costs)
    np.testing.assert_allclose(costs.iloc[:3]["mean"].sum(), costs.iloc[3]["mean"])
    pd.DataFrame(contrasts).to_csv(out / "paired_comparisons.csv", index=False)
    pd.DataFrame(incidence).to_csv(out / "london_bills.csv", index=False)
    costs.to_csv(out / "cost_components.csv", index=False)


def save(fig, out, basename, *, dpi=600):
    fig.savefig(out / (basename + ".png"), dpi=dpi, facecolor="white")
    fig.savefig(out / (basename + ".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def study_figures(root, out):
    fig, ax = plt.subplots(figsize=(6.3, 1.45))
    fig.subplots_adjust(left=.004, right=.996, top=.98, bottom=.02)
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    panels = [("Estimate response", "London household trial\n161 observed price events\nReserved-household check"),
              ("Design tariffs", "Common prices and constraints\nTrial or assumed response\nMonthly and adaptive designs"),
              ("Evaluate tariffs", "London peaks and bill limits\nERCOT gas use and valued costs\nConditional transfer scenario")]
    for x, (title, lines) in zip([.005,.35,.695],panels):
        ax.add_patch(Rectangle((x,.08),.30,.84,facecolor="#F3F6F8",edgecolor="#93A4AE",lw=.7))
        ax.text(x+.15,.73,title,ha="center",va="center",fontsize=9.0,weight="bold",color=BLUE)
        ax.text(x+.15,.41,lines,ha="center",va="center",fontsize=7.45,linespacing=1.45)
    for x in [.308,.653]:
        ax.add_patch(FancyArrowPatch((x,.50),(x+.039,.50),arrowstyle="-|>",mutation_scale=8,color=GRAY,lw=.8))
    save(fig,out,"Figure_1")

    events = pd.read_csv(root/"outputs/lcl_holdout_events.csv")
    fig, axes = plt.subplots(1,2,figsize=(6.30,2.85),sharex=True,sharey=True)
    fig.subplots_adjust(left=.12, right=.978, bottom=.30, top=.86, wspace=.14)
    for ax, group, label in zip(axes,["screened controls (main)","all controls (sensitivity)"],
                               ["(a) Screened controls","(b) All controls"]):
        frame = events.loc[events.kernel.eq(group)]
        if len(frame) != 161:
            raise ValueError(f"Unexpected number of historical trial events for {group}")
        ax.plot([-25,40],[-25,40],"--",color=GRAY,lw=.8)
        for band, color, marker in [("High",BLUE,"o"),("Low",RUST,"^")]:
            data = frame.loc[frame.band.eq(band)]
            ax.scatter(data.predicted,data.observed,s=18,c=color,marker=marker,alpha=.75,
                       edgecolors="white",linewidths=.35)
        ax.set(xlim=(-25,40),ylim=(-25,40),xticks=range(-20,41,10),yticks=range(-20,41,10))
        ax.set_title(label,loc="left",fontsize=9.0)
        ax.grid()
    axes[0].set_ylabel("Observed response (%)")
    fig.supxlabel("Predicted response (%)", y=.14, fontsize=8.5)
    handles = [Line2D([],[],linestyle="none",marker=m,color=c,label=l,markersize=5)
               for m,c,l in [("o",BLUE,"High price"),("^",RUST,"Low price")]]
    handles.append(Line2D([],[],ls="--",lw=.9,color=GRAY,label="1:1 line"))
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=8)
    save(fig,out,"Figure_2")


def london_plot(rev, out):
    archive = pd.read_csv(rev/"archive/london_gaps.csv").set_index("comparison")
    matches = pd.read_csv(rev/"london/comparisons.csv").set_index("response")
    obs = pd.read_csv(rev/"review/london/planner_replay.csv").set_index("plan")
    member = pd.read_csv(rev/"review/uncertainty/london_members.csv").set_index("design")
    groups = [
        ("Monthly MIP · full menu", [
            ("Imported matrix", "Monthly MIP B (July checked)"), ("Alternative July solution", "Monthly MIP B (original)"),
            ("Matched bands", "matched_bands"), ("Matched matrix", "matched_matrix"),
            ("Power matrix", "power_matrix"), ("Mixed-model design", "robust_matched")]),
        ("Monthly MIP · observed tariff patterns", [("Imported matrix", "observed_aalami"),
            ("Matched bands", "observed_matched_bands"), ("Matched matrix", "observed_matched_matrix")]),
        ("Adaptive PPO · full menu", [("Trial response", "PPO A"), ("Imported matrix", "PPO B")])]
    fig = plt.figure(figsize=(6.3, 4.48))
    ax = fig.add_axes([.36, .12, .54, .84])
    y = 0
    rows = []
    for (group, entries), color in zip(groups, [BLUE, GREEN, RUST]):
        ax.text(-.65, y, group, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8.1, fontweight="bold", color=color, clip_on=False)
        for label, key in entries:
            y += 1
            if key in archive.index:
                mid, lo, hi = archive.loc[key, ["optimism gap", "gap lo", "gap hi"]].to_numpy(float)
            elif key == "observed_matched_bands":
                mid = obs.at[key, "appraisal gap pp"]
                lo, hi = member.loc[key, ["gap month lo", "gap month hi"]]
            else:
                mid, lo, hi = matches.loc[key, ["gap pp", "gap 2.5%", "gap 97.5%"]]
            rows.append([group, label, mid, lo, hi])
            ax.text(-.04, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
            ax.hlines(y, lo, hi, lw=1.8, color=color)
            ax.plot(mid, y, "o", color=color, ms=4.5)
            ax.text(1.04, y, f"{mid:.2f}", transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=8, color=color)
        y += 1.6
    ax.set(xlim=(-.35, 10.8), ylim=(y-.9, -.65), yticks=[], xticks=[0,2,4,6,8,10],
           xlabel="Projected minus evaluated daily peak cut (percentage points)")
    ax.axvline(0, lw=.7, color=GRAY)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    pd.DataFrame(rows, columns=["group","design","gap","month_low","month_high"]).to_csv(out/"london_plot.csv", index=False)
    save(fig, out, "Figure_3")


def fuel_plot(rev, out):
    projection = pd.read_csv(rev/"archive/ercot_full_fleet_gaps.csv").set_index("comparison")
    members = pd.read_csv(rev/"review/uncertainty/ercot2024_members.csv").set_index("method")
    names = [("mip_A","MIP · trial response"), ("mip_B","MIP · imported matrix"),
             ("rl_A","PPO · trial response"), ("rl_B","PPO · imported matrix")]
    fig, ax = plt.subplots(figsize=(6.3, 2.65))
    fig.subplots_adjust(left=.265, right=.97, bottom=.34, top=.97)
    for i, (key, _) in enumerate(names):
        v = members.loc[key]
        if key in projection.index:
            p = -projection.at[key, "projection"]
            ax.plot([p, v["mean"]], [i,i], lw=1, color="#A4AEB3", zorder=1)
            ax.plot(p, i, marker="D", color=RUST, ms=5)
        ax.hlines(i, v["joint lo"], v["joint hi"], color=BLUE, linewidth=2.0)
        ax.plot(v["mean"], i, marker="o", color=BLUE, ms=5.4)
    ax.axvline(0, color=GRAY, lw=.9, zorder=0)
    ax.set(yticks=range(4), yticklabels=[label for _,label in names], ylim=(3.5,-.5), xlim=(-2.22,.80),
           xlabel="Change in gas fuel (million MMBtu per month)")
    ax.grid(axis="x")
    fig.legend(handles=[Line2D([],[],marker="D",color=RUST,linestyle="none",label="Design projection"),
                        Line2D([],[],marker="o",color=BLUE,lw=1.8,label="Evaluation and joint 95% interval")],
               loc="lower center", ncol=2, frameon=False, fontsize=8.2)
    save(fig, out, "Figure_4")


def stress_plots(rev, out):
    stress = pd.read_csv(rev/"ercot2023/stress.csv").set_index("scenario")
    transfer = pd.read_csv(rev/"review/ercot2023/transfer_sensitivity.csv").set_index(["analysis","setting"])
    cross = pd.read_csv(rev/"review/ercot2023/level_crossing.csv").iloc[0]
    level, hot = transfer.loc["level"].sort_index(), transfer.loc["hot_high"].sort_index()
    fig, axes = plt.subplots(1,2, figsize=(6.30,2.68))
    fig.subplots_adjust(left=.12,right=.985,top=.86,bottom=.24,wspace=.46)
    x=100*level.index
    ax=axes[0]
    ax.fill_between(x,level.fuel_lo,level.fuel_hi,color=BLUE,alpha=.14,lw=0)
    ax.axvspan(100*cross.lower_level,100*cross.upper_level,color="#E8CE96",alpha=.62,zorder=0)
    ax.axvline(100*cross.interpolated_level,color=RUST,ls=":",lw=1.1)
    ax.plot(x,level.fuel_million_mmbtu,color=BLUE,marker="o",ms=3.8)
    ax.set(title="(a) Baseline load", xlabel="Baseline level change (%)", ylabel="Fuel change\n(million MMBtu/month)")
    ax=axes[1]
    ax.plot(hot.index,stress.loc[["Hot 0.5","Reference","Hot 1.5","Hot 2"],"fuel change million MMBtu"],
            color=BLUE,marker="s",ms=4,label="Both bands")
    ax.plot(hot.index,hot.fuel_million_mmbtu,color=RUST,marker="o",ms=4,label="High only")
    ax.set(title="(b) Hot-day response", xlabel="Response multiplier",xticks=hot.index)
    ax.legend(frameon=False,fontsize=7.4)
    for ax in axes:
        ax.axhline(0,color=GRAY,lw=.8)
        ax.grid(axis="y")
    save(fig, out, "Figure_5")

    scenarios = [("Design projection",None), ("Reference",None), ("Level −3.2%",None),
                 ("Participation 10%",None), ("Gas 50%",None), ("Hourly gas share",None),
                 ("Baseline −0.3%",("level",-.003)), ("Baseline −0.2%",("level",-.002)),
                 ("Hot High only ×2",("hot_high",2.0))]
    fig, ax=plt.subplots(figsize=(6.3,3.23))
    fig.subplots_adjust(left=.29,right=.975,bottom=.21,top=.96)
    for i,(label,key) in enumerate(scenarios):
        if key is None:
            mid,lo,hi=stress.loc[label,["fuel change million MMBtu","fuel 2.5%","fuel 97.5%"]]
        else:
            mid,lo,hi=transfer.loc[key,["fuel_million_mmbtu","fuel_lo","fuel_hi"]]
        ax.hlines(i,lo,hi,color=BLUE,lw=1.7)
        ax.plot(mid,i,"o",color=BLUE,ms=4.7)
    ax.axvline(0,color=GRAY,lw=.9)
    ax.set(yticks=range(len(scenarios)),yticklabels=[s[0] for s in scenarios],ylim=(8.5,-.5),
           xlabel="Change in gas fuel (million MMBtu per month)")
    ax.grid(axis="x")
    save(fig, out, "Figure_6")


def heat_rate_plot(root, out):
    report = (root/"outputs/dispatch_validation.md").read_text(encoding="utf-8")
    section = report.split("## 4. Marginal heat rate", 1)[1]
    panels = [("In sample: Jan-Aug fit, Jan-Aug hours","(a) January–August fit"),
              ("Out of sample: Jan-Aug fit, Sep-Dec hours","(b) September–December test")]
    fig, axes = plt.subplots(1,2,figsize=(6.3,2.72),sharey=True)
    fig.subplots_adjust(left=.135,right=.984,top=.84,bottom=.33,wspace=.19)
    records = []
    for ax, (heading,title) in zip(axes,panels):
        segment = section.split("**"+heading+"**",1)[1].lstrip().split("\n\n",1)[0]
        cells = [[v.strip() for v in line.strip("|").split("|")] for line in segment.splitlines()]
        frame = pd.DataFrame(cells[2:],columns=cells[0])
        if len(frame)!=5 or not frame.hours.str.match(r"^Q[1-5] ").all():
            raise ValueError("Marginal heat-rate quintiles are missing.")
        x=np.arange(1,6)
        actual = frame["actual"].astype(float)
        low, high=(frame["actual 95% CI"].str.split(" to ",expand=True).astype(float)[k] for k in (0,1))
        model=frame["C"].astype(float)
        ax.fill_between(x,low,high,color=BLUE,alpha=.13,lw=0)
        ax.plot(x,actual,color=BLUE,marker="o",ms=4)
        ax.plot(x,model,color=RUST,marker="s",ms=4,linestyle="--")
        ax.set(xticks=x,xticklabels=[f"Q{k}" for k in x],title=title)
        ax.grid(axis="y")
        for k, a, lo, hi, m in zip(x,actual,low,high,model):
            records.append([heading,k,a,lo,hi,m])
    axes[0].set_ylabel("Marginal heat rate\n(MMBtu per MWh gross)")
    fig.supxlabel("Non-CHP gas-output quintile",y=.14,fontsize=8.5)
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",label="CEMS slope"),
                        Line2D([],[],color=RUST,linestyle="--",marker="s",label="Model slope")],
               loc="lower center",ncol=2,frameon=False,fontsize=8)
    pd.DataFrame(records,columns=["period","quintile","cems","low","high","model_C"]).to_csv(out/"heat_rate_bins.csv",index=False)
    save(fig,out,"Figure_S1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.root/"outputs/energy_economics"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.4,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":GRAY,"axes.axisbelow":True,
                         "grid.color":"#DCE4E9","grid.linewidth":.5,"pdf.fonttype":42})
    paired_tables(args.root, out)
    study_figures(args.root, out)
    revision = args.root/"outputs/revision"
    london_plot(revision,out)
    fuel_plot(revision,out)
    stress_plots(revision,out)
    heat_rate_plot(args.root,out)


if __name__ == "__main__":
    main()
