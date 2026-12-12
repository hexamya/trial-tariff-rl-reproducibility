"""London secondary analysis. Hold the daily menu fixed and cap monthly active days."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import run_revision_london as rl
from ttrl.s3 import mip


def run(out: Path):
    out.mkdir(exist_ok=True, parents=True)
    inputs = rl.ld.LondonInputs.load()
    trial = inputs.days.period.eq("trial").to_numpy()
    dates = pd.DatetimeIndex(inputs.days.loc[trial, "tday"])
    history, off = rl.schedule_on_grid(dates)
    patterns = rl.pt.candidate_patterns()
    observed = set(map(tuple, history))
    patterns = patterns[[tuple(p) in observed for p in patterns]]
    assert not patterns[0].any()
    caps = pd.Series(history.any(axis=1), index=dates.strftime("%Y-%m")).groupby(level=0).sum()
    months = list(caps.index)
    pd.DataFrame(history, index=dates, columns=rl.tf.BLOCK_LABELS).to_csv(out/"historical.csv", index_label="date")
    print(len(patterns), "patterns,", off, "rounded slots. Monthly caps", caps.tolist())
    models = rl.calibrate(inputs, history, trial, rl.TrialResponse(rl.point_kernel()), save=False)
    arr = rl.kernel_arrays()
    train, ev = rl.le.member_split(arr.n_members)
    cfg = rl.le.LondonConfig.from_settings(rl.S2Settings.load(), months, train)
    evaluator = rl.le.LondonTariffEnv(inputs, rl.TrialResponse(arr), cfg, seed=0)
    for name in ("bands", "matrix"):
        response = rl.AssumedResponse(models["matched_"+name])
        own = rl.le.LondonTariffEnv(inputs, response, cfg, seed=0)
        planner = rl.pl.MonthlyMIP(response.effect(patterns)[None], patterns)
        for month in months:
            prefix = out / f"{name}_{month}"
            own.reset(options={"month": month, "member": 0})
            model = planner._model(own, None, {})
            model.active_day_cap = int(caps[month])
            choice, info = mip.solve(model, time_limit=120, mip_gap=.001)
            record = dict(model=name, month=month, limit=model.active_day_cap, **info)
            if info["objective"] is not None:
                blocks = patterns[choice]
                used = int(blocks.any(axis=1).sum())
                assert used <= model.active_day_cap
                record["used"] = used
                planner.cache[month] = blocks
                design = rl.hs.evaluate(own, planner, [month], [0]).assign(world="design")
                evaluation = rl.hs.evaluate(evaluator, planner, [month], ev).assign(world="evaluation")
                data = pd.concat([design, evaluation], ignore_index=True)
                assert not data.invalid_days.any() and all(np.array_equal(b,blocks) for b in data.blocks)
                assert not design.violated.any(), design.iloc[0].to_dict()
                data.drop(columns=["blocks","effect","day_idx"]).to_parquet(prefix.with_suffix(".parquet"),index=False)
                pd.DataFrame(blocks, columns=rl.tf.BLOCK_LABELS).to_csv(prefix.with_suffix(".csv"),index=False)
            pd.DataFrame([record]).to_csv(out/f"status_{name}_{month}.csv",index=False)
            print(name, month, "status",info["status"],"gap",info["mip_gap"], "active",record.get("used"),"/",model.active_day_cap,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=rl.OUTPUTS/"ee_round2"/"runs")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Select an empty output directory to preserve the recorded solves.")
    run(args.out)
