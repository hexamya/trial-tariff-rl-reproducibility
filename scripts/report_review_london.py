"""Compare the London matched responses on the same schedules and historical menu."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from build_london_env import schedule_on_grid
from run_revision_london import OUT as SCHEDULES, calibrate, point_kernel, solve_case
from ttrl.env import fastkernel as fk
from ttrl.env import london as ld
from ttrl.env import london_env as le
from ttrl.env import tariff as tf
from ttrl.env.responses import AssumedResponse, TrialResponse
from ttrl.env.rewards import S2Settings
from ttrl.paths import OUTPUTS, ROOT
from ttrl.reporting import md_table
from ttrl.s3 import harness as hs
from ttrl.s3.baselines import ScheduleReplay


OUT = OUTPUTS / "revision" / "review" / "london"
MATCHED = ("matched_bands", "matched_matrix")


def replay(env: le.LondonTariffEnv, inputs: ld.LondonInputs, month: str, blocks: np.ndarray) -> dict:
    days = inputs.days[inputs.days.month.eq(month)].tday
    assert len(days) == len(blocks)
    policy = ScheduleReplay(dict(zip(map(pd.Timestamp, days), blocks, strict=True)))
    record = hs.run_month(env, policy, month, 0)
    np.testing.assert_array_equal(record["blocks"], blocks)
    return record


def matched_episodes(directory, name: str, months: list[str]) -> pd.DataFrame:
    data = pd.concat([pd.read_parquet(directory / f"{name}_{month}.parquet") for month in months], ignore_index=True)
    retained = data[data.objective.notna() & data.world.eq("evaluation")]
    if retained.duplicated(["month", "member"]).any():
        raise ValueError(f"Duplicate evaluation episodes for {name}")
    return retained


def comparison(a: pd.DataFrame, b: pd.DataFrame, menu: str) -> dict:
    cols = ["daily_peak_cut_pct", "violated"]
    both = a.set_index(["month", "member"])[cols].join(
        b.set_index(["month", "member"])[cols], lsuffix="_bands", rsuffix="_matrix", how="inner"
    )
    compliant = both[~(both.violated_bands | both.violated_matrix)]
    means = compliant.groupby("month")[["daily_peak_cut_pct_bands", "daily_peak_cut_pct_matrix"]].mean().mean()
    return {"menu": menu, "common episodes": len(both), "compliant episodes": len(compliant),
            "compliant months": compliant.index.get_level_values("month").nunique(),
            "bands evaluated peak cut %": means.daily_peak_cut_pct_bands,
            "matrix evaluated peak cut %": means.daily_peak_cut_pct_matrix}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = ld.LondonInputs.load()
    in_trial = inputs.days.period.eq("trial").to_numpy()
    history, _ = schedule_on_grid(pd.DatetimeIndex(inputs.days.loc[in_trial, "tday"]))
    months = sorted(inputs.days.loc[in_trial, "month"].unique())
    point = TrialResponse(point_kernel())
    models = calibrate(inputs, history, in_trial, point, save=False)
    solve_case("observed_matched_bands", inputs, history, point, models, months, 60.0, out=OUT)
    cfg = le.LondonConfig.from_settings(S2Settings.load(), months, np.array([0]))
    no_windows = TrialResponse(fk.KernelArrays(point.arrays.in_event, point.arrays.dur_dev,
                                              np.zeros_like(point.arrays.window)))
    evaluators = {"trial_point": point, "trial_without_windows": no_windows,
                  **{name: AssumedResponse(models[name]) for name in (*MATCHED, "aalami")},
                  "normal_anchor": AssumedResponse(replace(models["aalami"], p0=tf.PRICE[tf.NORMAL]))}
    envs = {name: le.LondonTariffEnv(inputs, response, cfg, seed=0) for name, response in evaluators.items()}
    like = [(SCHEDULES, name) for name in (*MATCHED, "observed_matched_matrix", "aalami")]
    like.append((OUT, "observed_matched_bands"))
    rows, clock_rows = [], []
    for directory, plan in like:
        for month in months:
            blocks = pd.read_csv(directory / f"{plan}_{month}.csv").to_numpy(np.int8)
            base = inputs.baseline[inputs.days.month.eq(month)]
            peak_slot = base.argmax(axis=1)
            high_at_peak = tf.slot_bands(blocks)[np.arange(len(blocks)), peak_slot] == tf.HIGH
            counts = (blocks == tf.HIGH).sum(axis=0)
            clock_rows.extend({"plan": plan, "month": month, "block": name, "high_blocks": count,
                               "high_at_daily_base_peak": high_at_peak.sum(), "days": len(blocks)}
                              for name, count in zip(tf.BLOCK_LABELS, counts, strict=True))
            for evaluator, env in envs.items():
                rec = replay(env, inputs, month, blocks)
                rows.append({"plan": plan, "evaluator": evaluator, "month": month,
                             "peak_cut_pct": rec["daily_peak_cut_pct"], "breach": rec["violated"]})
    raw = pd.DataFrame(rows)
    scores = raw.pivot(index=["plan", "month"], columns="evaluator", values="peak_cut_pct")
    scores["bands_gap"] = scores.matched_bands - scores.trial_point
    scores["matrix_gap"] = scores.matched_matrix - scores.trial_point
    scores["windows_contribution"] = scores.trial_point - scores.trial_without_windows
    scores["anchor_contribution"] = scores.normal_anchor - scores.aalami
    scores.reset_index().to_csv(OUT / "fixed_schedules_by_month.csv", index=False)
    fixed = scores.groupby("plan").mean()
    fixed.to_csv(OUT / "fixed_schedule_scores.csv")

    clock_data = pd.DataFrame(clock_rows)
    clock = clock_data.groupby(["plan", "block"]).high_blocks.sum().unstack("block").reindex(columns=tf.BLOCK_LABELS)
    clock = 100 * clock.div(clock.sum(axis=1), axis=0)
    peak_days = clock_data[clock_data.block.eq(tf.BLOCK_LABELS[0])].groupby("plan")[["high_at_daily_base_peak", "days"]].sum()
    clock["High at baseline peak, % of days"] = 100 * peak_days.high_at_daily_base_peak / peak_days.days
    clock.to_csv(OUT / "high_timing.csv")

    evals = {name: matched_episodes(directory, name, months) for directory, name in like if name != "aalami"}
    feasibility = pd.DataFrame([comparison(evals["matched_bands"], evals["matched_matrix"], "Full menu"),
                                comparison(evals["observed_matched_bands"], evals["observed_matched_matrix"], "Observed menu")])
    feasibility.to_csv(OUT / "joint_compliance.csv", index=False)
    rows = []
    for directory, plan in like:
        values = pd.concat([pd.read_parquet(directory / f"{plan}_{m}.parquet") for m in months], ignore_index=True)
        kept = values[values.objective.notna()]
        design = kept[kept.world.eq("design")].groupby("month").mean(numeric_only=True)
        difference = design.daily_peak_cut_pct - design.objective / design.days
        evaluated = kept[kept.world.eq("evaluation")]
        rows.append({"plan": plan, "months with feasible design": len(design),
                     "months at solver limit": kept[kept.solver_status.eq(1)].month.nunique(),
                     "largest reported solver gap %": 100 * kept.mip_gap.max(),
                     "design replay minus tabulated peak cut pp": difference.mean(),
                     "largest absolute replay difference pp": difference.abs().max(),
                     "design cut %": design.daily_peak_cut_pct.mean(),
                     "evaluation cut %": evaluated.groupby("month").daily_peak_cut_pct.mean().mean(),
                     "evaluation breach %": 100 * evaluated.violated.mean()})
    status = pd.DataFrame(rows)
    status["appraisal gap pp"] = status["design cut %"] - status["evaluation cut %"]
    status.to_csv(OUT / "planner_replay.csv", index=False)
    text = (
        "# London appraisal at matched event magnitudes\n\n"
        "Generated by scripts/report_review_london.py. The observed-menu price-band comparison uses the same "
        "recorded candidate days as the observed-menu matrix comparison. The fixed-schedule replay exchanges "
        "the design response while holding the schedules fixed, or removes the trial window terms while keeping "
        "its within-event terms. The Normal-anchor sensitivity changes only the imported matrix's zero-response "
        "price on the same schedule. These are diagnostics of simulated appraisal differences.\n\n"
        + md_table(fixed.reset_index(), floatfmt="{:.3f}") + "\n\n"
        "High-block shares, and share of days in which a High band covers the baseline load peak.\n\n"
        + md_table(clock.reset_index(), floatfmt="{:.2f}") + "\n\n"
        "Joint compliance conditions on evaluation episodes that satisfy both models' resulting schedules, "
        "so the reported peak cuts are descriptive for the selected subset.\n\n"
        + md_table(feasibility, floatfmt="{:.3f}") + "\n\n"
        "The solver comparison reports mean and maximum differences between exact replay in the design "
        "environment and the tabulated objective divided by the number of days.\n\n"
        + md_table(status, floatfmt="{:.3f}") + "\n"
    )
    (ROOT / "docs" / "reports" / "review_london_timing.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
