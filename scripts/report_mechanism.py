from pathlib import Path
import pandas as pd
import numpy as np
import shutil
out=Path("outputs/ee_revised")
inputs=out/"inputs"
tables=out/"tables"
tables.mkdir(parents=True,exist_ok=True)
c=pd.read_csv(inputs/"contributions.csv")
assert c.shape[0]==4*12*4*50 and not c.duplicated(["plan","month","category","member"]).any()
c["gap"]=c.design-c.evaluated
print("Annual contributions, pp by day type (all days in each denominator)")
print(c.groupby(["plan","category"])[["design","evaluated","gap"]].mean().round(6))
c.groupby(["plan","category"])[["design","evaluated","gap"]].mean().to_csv(out/"q1_contributions.csv")
def span(x,k):
    rng=np.random.default_rng(20261124)
    starts=rng.integers(0,12,(10000,12//k))
    rows=((starts[:,:,None]+np.arange(k))%12).reshape(10000,12)
    members=rng.integers(0,50,(10000,1))
    return np.quantile(x[rows,members].mean(1),[.025,.975])
contrasts=[]
for subset in ["total","low","everything else","high","both","normal"]:
    ds=c if subset=="total" else c[c.category!="low"] if subset=="everything else" else c[c.category==subset]
    frame=ds.pivot_table(index=["month","member"],columns="plan",values="gap",aggfunc="sum")
    orig=(frame["original M"]-frame["original B"]).unstack().values
    cap=(frame["capped M"]-frame["capped B"]).unstack().values
    for stage,x in [("original",orig),("capped",cap),("narrowing",orig-cap)]:
        contrasts.append([subset,stage,x.mean(),*span(x,1),*span(x,4),int((x.mean(1)>0).sum())])
diag=pd.DataFrame(contrasts,columns=["type","setting","estimate","lo","hi","lo4","hi4","positive_months"])
print(diag.round(5).to_string(index=False))
diag.to_csv(out/"q1_contrasts.csv",index=False)


by_peak=pd.read_csv(inputs/'peaks.csv')
by_peak['old_peak_gap']=by_peak.design_at_base-by_peak.trial_at_base
by_peak['peak_relocation_term']=by_peak.design-by_peak.trial-by_peak.old_peak_gap
print('Low-only days, evaluating at original peak or recomputing daily maximum')
print(by_peak.groupby('plan').agg({c:('sum' if i in (2,3,4,9) else 'mean') for i,c in enumerate(by_peak.columns) if i>=2}).round(5).to_string())
print('Fraction of capped gap on Low only days',diag.estimate.iloc[4]/diag.estimate.iloc[1])
by_peak.to_csv(out/'q1_low_days.csv',index=False)
# Figure 4. Discount-only days and peak contributions.
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


d=pd.read_csv(out/"q1_contrasts.csv").set_index(["type","setting"])
r=pd.read_csv(out/"q1_contributions.csv").set_index(["plan","category"])
blue,orange,ink,gray="#126284","#B14923","#152C3B","#546871"
plt.rcParams.update({"font.size":8.2,"font.family":"DejaVu Sans","text.color":ink,
    "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":ink,"pdf.fonttype":42})
fig,(a,b)=plt.subplots(1,2,figsize=(7.5,3.55),gridspec_kw={"width_ratios":[1.06,1]})
fig.subplots_adjust(left=.122,right=.98,bottom=.255,top=.735,wspace=.47)
for ax in (a,b):
    for side in ax.spines.values():side.set_visible(False)
    ax.tick_params(length=0,pad=4,labelsize=7.7)
    ax.grid(axis='x',color="#D8E1E4",lw=.45)
    ax.set_axisbelow(True)
    ax.axvline(0,color=gray,lw=.85)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: '0' if not v else f'{v:g}'.replace('-','−')))
for x,title,desc in [(0.026,'A   Difference in appraisal gaps','Matrix minus price bands, percentage points'),(.545,'B   Low-only days under the cap','Contribution to peak reduction, percentage points')]:
    fig.text(x,.93,title,fontsize=9.5,weight='bold')
    fig.text(x,.87,desc,fontsize=7.5,color=gray)
a.set(yticks=[2,1,0],yticklabels=['All days','Low only','Other days'],ylim=(-.48,2.48),xticks=[0,.5,1,1.5,2],xlim=(-.35,2.27))
for y,k in [(2,"total"),(1,"low"),(0,"everything else")]:
    for j,(s,col,m) in enumerate([("original",blue,"o"),("capped",orange,"s")]):
        row=d.loc[k,s]
        yy=y+.16-j*.32
        a.plot([row.lo,row.hi],[yy,yy],color=col,lw=1.45)
        a.plot(row.estimate,yy,marker=m,color=col,ms=4.4)
b.set(yticks=[1,0],yticklabels=['Price bands','Matrix'],ylim=(-.55,1.55),xticks=[-.2,0,.2,.4],xlim=(-.23,.50))
for y,key in [(0,"capped M"),(1,"capped B")]:
    row=r.loc[key,"low"]
    b.plot([row.evaluated,row.design],[y,y],lw=1.6,color="#9ca9af")
    for v,dy,col,mark in [(row.design,.20,blue,"D"),(row.evaluated,-.22,orange,"o")]:
        b.plot(v,y,marker=mark,color=col,ms=5)
        b.text(v,y+dy,format(v,'.3f').replace('-','−'),va='center',ha='center',color=col,weight='bold',fontsize=7.7)
for ax,markers,labels in [(a,'os',['Original','Capped']),(b,'Do',['Projected','Evaluated'])]:
    handles=[Line2D([],[],marker=m,linestyle='none',color=c,ms=4.7) for m,c in zip(markers,(blue,orange))]
    ax.legend(handles,labels,ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.50,-.14),fontsize=7.7,handletextpad=.17,columnspacing=1.2)
fig.text(.026,.069,'Low-only days contain a discounted block and no High block. Contributions use all days in each month.',fontsize=7.35,color=gray)
fig.text(.026,.025,'Panel A shows paired 95% resampling intervals. Day types are defined separately for each plan.',fontsize=7.35,color=gray)
fig.savefig(out/'Figure_4.png',dpi=500)
fig.savefig(out/'Figure_4.pdf')

import csv
def write(t,head,rows):
    with (tables/f"Table_{t}.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)
def read(t):
    with Path(f"outputs/ee_round2/tables/Table_S{t}.csv").open(encoding="utf8") as f:
        return list(csv.reader(f))[1:]
active=read(20)[0][2:]
plans=read(21)
rev=read(24)
write(3,["Rule","Model","Active days","Projected (%)","Evaluated (%)","Gap (pp)","Below floor (%)","Shortfall (pp)"],
      [["Original" if i<2 else "Capped",x[0].split()[-1].capitalize(),active[i],*x[1:4],x[-1],rev[i][-1]] for i,x in enumerate(plans)])
def f(x):
    return f"{x:.3f}".replace("-","−")
def span_text(a,b):
    return f(a)+" to "+f(b)
rows=[]
for rule in ("original","capped"):
    for category,label in [("low","Low only"),("everything else","Other days"),("total","All days")]:
        x=d.loc[category,rule]
        rows.append([rule.capitalize(),label,f(x.estimate),span_text(x.lo,x.hi),span_text(x.lo4,x.hi4)])
write("S28",["Rule","Tariff days","Gap Δ (pp)","One month","Four months"],rows)
p=pd.read_csv(inputs/"score.csv")
rows=[]
for key in ("original B","original M","capped B","capped M"):
    g=by_peak.loc[by_peak.plan==key]
    rows.append([key[0].upper()+key[1:],g.low_days.sum(),g.normal_peak_predicted_cut.sum(),f(g.design.mean()),f(g.trial.mean()),f(g.old_peak_gap.mean()),f(g.peak_relocation_term.mean())])
write("S27",["Plan","Low only","Cuts at peak","Projected","Evaluated","Old peak gap","Relocation"],rows)
rows=[]
for rule in ("original","capped"):
    joint=np.ones(12,bool)
    for plan in ("B","M"):
        subset=p.loc[p.name.eq(rule+' '+plan)]
        a,b=[subset.loc[subset.fraction.eq(v)].sort_values("month") for v in (0,.5)]
        joint &= a.inside.values & b.inside.values
        rows.append([rule.capitalize()+" "+plan,f(a.projected.mean()),f(b.projected.mean()),f((b.projected.values-a.projected.values).mean()),a.inside.sum(),b.inside.sum(),int((a.inside.values & b.inside.values).sum())])
    print(rule,"all four revenue tests",joint.sum())
print(pd.read_csv(inputs/"overlap.csv"))
write(4,["Schedule","Bands (%)","Matrix (%)","Δ (pp)","B passes","M passes","Both"],rows)
e=pd.read_csv(inputs/"evenings.csv").set_index(["month","weekend","low"]).unstack()
valid=e.dropna(subset=[("n",True),("n",False)])
rows=[]
for period,col in [("2013","trial"),("Jul–Dec 2013","trial"),("52 weeks earlier","placebo"),("Paired change","change")]:
    v=valid if period=="2013" else valid.loc[7:]
    def diff(c):
        return 1000*(v[c,True]-v[c,False])
    y=diff(col) if col!="change" else diff("trial")-diff("placebo")
    assert y.notna().all()
    weights=v["n",True]
    mths=v.index.get_level_values(0)
    loo=[np.average(y[mths!=k],weights=weights[mths!=k]) for k in mths.unique()]
    rows.append([period,len(mths.unique()),len(v),int(weights.sum()),int(v["n",False].sum()),f(np.average(y,weights=weights)),span_text(min(loo),max(loo))])
print("Available dates by category",e.n.sum())
write("S29",["Calendar","Months","Strata","Low only","Inactive","Δ (Wh)","Omit one month"],rows)
for t,old in [("S26",3),(5,4)]:
    shutil.copyfile(f"outputs/energy_economics/tables/Table_{old}.csv",tables/f"Table_{t}.csv")

# Reconstruct the final numbering after running the five earlier reports.
for key in ["1","2","6","7"]+["S"+str(i) for i in range(1,26)]:
    folder="energy_economics"
    if key in ("S2","S17","S18","S19"):
        folder="ee_revision"
    if key in ("S15","S16","S20","S21","S22","S23","S24","S25"):
        folder="ee_round2"
    name=f"Table_{key}.csv"
    shutil.copyfile(Path("outputs")/folder/"tables"/name,tables/name)
for i,j in [("2","2"),("3","3"),("5","4"),("6","5"),("7","6"),("S1","S1")]:
    for ext in ("pdf","png"):
        shutil.copyfile(Path("outputs")/("ee_round2" if i=="3" else "energy_economics")/f"Figure_{j}.{ext}",out/f"Figure_{i}.{ext}")

from matplotlib.patches import FancyBboxPatch
plt.close("all")
fig,ax=plt.subplots(figsize=(7.5,3.5))
fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis("off")
def box(x,y,w,h,title,body,color=blue,bg="#EFF6F8"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=0.014",facecolor=bg,edgecolor=color,linewidth=.85))
    ax.text(x+w/2,y+h*.69,title,ha="center",va="center",weight="bold",fontsize=8.8,color=color)
    ax.text(x+w/2,y+h*.32,body,ha="center",va="center",fontsize=7.8,linespacing=1.35)
def arrow(x,y,X,Y):
    ax.annotate("",xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",lw=1,color=gray,shrinkA=1,shrinkB=1))
ax.text(.014,.94,"London    |    Same historical event means and menu of 35 daily patterns",color=ink,weight="bold",fontsize=10.2)
for y,model,detail,plan,col,bg in [(.615,"Price bands","Response by current price","B",blue,"#EFF6F8"),(.32,"Elasticity matrix","Response across hours","M",orange,"#FFF4EE")]:
    box(.018,y,.275,.215,model,detail,col,bg)
    arrow(.30,y+.108,.35,y+.108)
    box(.355,y,.238,.215,"Schedule "+plan,"Projected peak cut",col,bg)
    arrow(.6,y+.108,.655,y+.108)
box(.66,.32,.322,.51,"Common trial model","Evaluate both schedules\nPeak cuts and revenue\n\nCompare projections with\nevaluated outcomes",ink,"#F2F5F6")
ax.text(.018,.236,"Repeat with a monthly limit on active days. Each planner chooses a new schedule.",fontsize=8.2,weight="bold")
ax.axhline(.182,xmin=.018,xmax=.982,color="#ACC0CA",lw=.7)
ax.text(.018,.111,"ERCOT    |    Separate transfer scenario",weight="bold",fontsize=9.3)
ax.text(.018,.035,"Apply London response assumptions to Texas load and compare gas use, emissions and capacity value.",fontsize=7.9)
fig.savefig(out/"Figure_1.pdf")
fig.savefig(out/"Figure_1.png",dpi=500)
