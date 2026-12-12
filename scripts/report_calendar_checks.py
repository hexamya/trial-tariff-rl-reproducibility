"""Post hoc weighting and compliance checks on archived evaluation rows only."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "outputs"
KEY = ["month", "member"]


def london(model):
    runs = ROOT / "ee_round2" / "runs"
    records = pd.concat([pd.read_parquet(runs / f"{model}_2013-{i:02d}.parquet")
                         for i in range(1, 13)])
    design = records[records.world == "design"].set_index("month")
    replay = records[records.world == "evaluation"].set_index(KEY).sort_index()
    cut = replay.daily_peak_cut_pct
    gap = (-cut).add(design.daily_peak_cut_pct, level="month")
    assert len(design) == 12 and len(replay) == 600 and replay.index.is_unique
    assert cut.unstack().shape == (12, 50) and gap.notna().all()
    return cut, gap, replay.days


def texas(model):
    df = pd.read_parquet(ROOT / "test2024" / f"mip_{model}.parquet")
    df = df[(df.world == "realised") & (df.m == 1)].set_index(KEY).sort_index()
    assert len(df) == 600 and df.index.is_unique
    assert df.violated.eq(df.revenue_ratio.gt(1.03 + 1e-12)).all()
    return df


def report():
    b, gb, days = london("bands")
    m, gm, other = london("matrix")
    assert days.equals(other)
    for label, value in [("Evaluated cut B-M", b-m), ("Gap M-B", gm-gb)]:
        print(label, "equal months", value.mean(), "equal days", np.average(value, weights=days))
    a, b = texas("A"), texas("B")
    assert a.index.equals(b.index)
    both = ~(a.violated | b.violated)
    counts = both.groupby(level="month").sum()
    print("Joint compliance", int(both.sum()), "of", len(both), counts.to_dict())
    for label, diff in [("Fuel", b.s4_fuel-a.s4_fuel), ("Cost", a.reward-b.reward)]:
        print(label, "all, selected cells, selected months (millions)",
              diff.mean()/1e6, diff[both].mean()/1e6,
              diff[both].groupby(level="month").mean().mean()/1e6)


if __name__ == "__main__":
    report()
