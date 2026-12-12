"""Gas-fleet transfer diagnostics and a common-menu planner comparison on 2023 loads."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from build_london_env import schedule_on_grid
from evaluate_s3 import S4Eval, ercot_envs
from run_revision_ercot import OUT as ORIGINAL_STRESS, fleet_fuel, matched_hours
from run_revision_london import calibrate, point_kernel
from run_s3_baselines import kernel_arrays
from run_s3_rl import FINAL_DIR
from ttrl.env import ercot_env as ee
from ttrl.env import fastkernel as fk
from ttrl.env import london as ld
from ttrl.env import london_env as le
from ttrl.env import tariff as tf
from ttrl.env.responses import AssumedResponse, TrialResponse
from ttrl.env.rewards import S2Settings
from ttrl.paths import OUTPUTS, ROOT
from ttrl.reporting import md_table
from ttrl.s3 import harness as hs
from ttrl.s3 import patterns as pt
from ttrl.s3 import planners as pl
from ttrl.s3 import rl


OUT = OUTPUTS / "revision" / "review" / "ercot2023"
MONTHS = tuple(f"2023-{m:02d}" for m in range(1, 13))
LEVELS = (-0.011, -0.005, -0.003, -0.002, 0.0, 0.003)
HIGH_FACTORS = (0.5, 1.0, 1.5, 2.0)
PLAN_CASES = ("trial_point", "aalami", "matched_bands", "matched_matrix")


def write_episode(frame: pd.DataFrame, path: Path) -> None:
    partial = path.with_suffix(".partial")
    frame.to_csv(partial, index=False)
    partial.replace(path)


def high_response(point: TrialResponse) -> TrialResponse:
    """Keep the original event masks and durations, with Low coefficients set to zero."""
    mask = np.array([1, 0])[None, :, None]
    a = point.arrays
    return TrialResponse(fk.KernelArrays(a.in_event * mask, a.dur_dev * mask, a.window * mask))


def stress(fleet: S4Eval, own: ee.ErcotTariffEnv, point: TrialResponse, months: list[str]) -> None:
    high_only = high_response(point)
    year = fleet.days.year
    for seed in range(3):
        agent = rl.load_agent(FINAL_DIR / f"ercot_B_all_s{seed}.pt", own)
        for month in months:
            path = OUT / f"stress_{seed}_{month}.csv"
            if path.exists():
                continue
            start = perf_counter()
            episode = hs.run_month(own, agent, month, 0)
            blocks, days = episode["blocks"], episode["day_idx"]
            point_effect = point.effect(blocks)
            hot = fleet.days.temp_day[days] > ee.KERNEL_TEMP_MAX
            idx, raw = matched_hours(fleet.days, days, own.masked, point_effect)
            idx_h, high = matched_hours(fleet.days, days, own.masked, high_only.effect(blocks) * hot[:, None])
            idx_e, high_hours = matched_hours(fleet.days, days, own.masked,
                                             (tf.slot_bands(blocks) == tf.HIGH) * hot[:, None])
            np.testing.assert_array_equal(idx, idx_h)
            np.testing.assert_array_equal(idx, idx_e)
            base = year.residential[idx]
            hot_high_base = base * high_hours
            original = pd.read_parquet(ORIGINAL_STRESS / f"ppo_B_s{seed}_{month}.parquet").set_index("scenario")
            raw_load = base * (1 + raw / 100)
            np.testing.assert_allclose((raw_load - base).sum(), original.at["Reference", "electricity_mwh"], atol=1e-5)
            rows = []
            for name, values in (("level", LEVELS), ("hot_high", HIGH_FACTORS)):
                for value in values:
                    if name == "level":
                        delta = base * ((1 + raw / 100) * (1 + value) - 1)
                    else:
                        delta = base * (raw + (value - 1) * high) / 100
                    if (name == "level" and value == 0) or (name == "hot_high" and value == 1):
                        fuel, co2 = original.loc["Reference", ["fuel_mmbtu", "co2_t"]]
                    else:
                        fuel, co2 = fleet_fuel(fleet, idx, delta)
                    multiplier = value if name == "hot_high" else 1.0
                    rows.append({"analysis": name, "setting": value, "base_mwh": base.sum(),
                                 "load_mwh": delta.sum(), "fuel_mmbtu": fuel, "co2_t": co2,
                                 "hot_high_mwh": hot_high_base.sum(),
                                 "hot_high_effect": (hot_high_base * high * multiplier).sum()})
            write_episode(pd.DataFrame(rows).assign(month=month, seed=seed), path)
            print(f"Fixed PPO B seed {seed}, {month}: {perf_counter() - start:.1f}s", flush=True)


def plans(fleet: S4Eval, own: ee.ErcotTariffEnv, point: TrialResponse, months: list[str]) -> None:
    london = ld.LondonInputs.load()
    in_trial = london.days["period"].eq("trial").to_numpy()
    history, _ = schedule_on_grid(pd.DatetimeIndex(london.days.loc[in_trial, "tday"]))
    matrix = own.response.model
    matched = calibrate(london, history, in_trial, point, save=False, matrix=matrix)
    observed = {tuple(day) for day in history}
    patterns = np.array([p for p in pt.candidate_patterns() if tuple(p) in observed], dtype=np.int8)
    if not len(patterns) or np.any(patterns[0] != tf.NORMAL):
        raise ValueError("The common menu needs an all-Normal fallback in row zero.")
    point_env = ee.ErcotTariffEnv(own.days, point, own.cfg, seed=0)
    for case in PLAN_CASES:
        if case == "trial_point":
            response = point
            effects = pt.pattern_effects(patterns, point.arrays)
        else:
            response = AssumedResponse(matched[case])
            effects = response.effect(patterns)[None]
        design = ee.ErcotTariffEnv(own.days, response, own.cfg, seed=0)
        planner = pl.MonthlyMIP(effects, patterns, time_limit=60.0)
        for month in months:
            path = OUT / f"plan_{case}_{month}.csv"
            if path.exists():
                continue
            start = perf_counter()
            projected = hs.run_month(design, planner, month, 0)
            status = planner.log[-1]
            available = status["objective"] is not None
            row = {"case": case, "month": month, "status": status["status"], "relative_gap": status["mip_gap"],
                   "feasible_plan": available, "patterns": len(patterns), "days": projected["days"]}
            if available:
                evaluated = projected if case == "trial_point" else hs.run_month(point_env, planner, month, 0)
                np.testing.assert_array_equal(projected["blocks"], evaluated["blocks"])
                if projected["invalid_days"] or evaluated["invalid_days"]:
                    raise ValueError(f"Action grid changed a posted plan in {case}, {month}")
                row |= {"projection": fleet(projected["effect"], projected["day_idx"], design.masked)["s4_fuel"],
                        "evaluation": fleet(evaluated["effect"], evaluated["day_idx"], design.masked)["s4_fuel"],
                        "design_breach": projected["violated"], "eval_breach": evaluated["violated"]}
            row["elapsed_seconds"] = perf_counter() - start
            write_episode(pd.DataFrame([row]), path)
            print(f"{case} {month}: status {row['status']}, gap {row['relative_gap']}, "
                  f"{row['elapsed_seconds']:.1f}s", flush=True)


def report() -> None:
    episodes = pd.concat([pd.read_csv(p) for p in OUT.glob("stress_*.csv")], ignore_index=True)
    if len(episodes[["month", "seed"]].drop_duplicates()) != len(MONTHS) * 3:
        raise ValueError("All 36 fixed-schedule episodes are needed.")
    monthly = episodes.groupby(["analysis", "setting", "month"], as_index=False).mean(numeric_only=True)
    stress_summary = monthly.groupby(["analysis", "setting"]).agg(
        base_mwh=("base_mwh", "mean"), load_mwh=("load_mwh", "mean"),
        fuel_mmbtu=("fuel_mmbtu", "mean"), co2_t=("co2_t", "mean"),
        hot_high_mwh=("hot_high_mwh", "sum"), hot_high_effect=("hot_high_effect", "sum"),
        positive_months=("fuel_mmbtu", lambda values: (values > 0).sum()),
    ).reset_index()
    stress_summary["load_pct"] = 100 * stress_summary.load_mwh / stress_summary.base_mwh
    stress_summary["hot_high_pct"] = stress_summary.hot_high_effect / stress_summary.hot_high_mwh
    stress_summary["load_gwh"] = stress_summary.load_mwh / 1e3
    stress_summary["fuel_million_mmbtu"] = stress_summary.fuel_mmbtu / 1e6
    stress_summary["co2_kt"] = stress_summary.co2_t / 1e3
    rng = np.random.default_rng(20261124)
    index = rng.integers(0, len(MONTHS), (10_000, len(MONTHS)))
    bounds = []
    for _, group in monthly.groupby(["analysis", "setting"]):
        series = group.set_index("month").reindex(MONTHS).fuel_mmbtu.to_numpy() / 1e6
        bounds.append(np.quantile(series[index].mean(axis=1), (0.025, 0.975)))
    stress_summary[["fuel_lo", "fuel_hi"]] = np.asarray(bounds)
    cols = ["analysis", "setting", "load_gwh", "load_pct", "fuel_million_mmbtu", "fuel_lo", "fuel_hi", "co2_kt",
            "positive_months", "hot_high_pct"]
    summary = stress_summary[cols]
    summary.to_csv(OUT / "transfer_sensitivity.csv", index=False)
    level = summary[summary.analysis.eq("level")].set_index("setting").fuel_million_mmbtu.sort_index()
    near_zero = level.loc[:0.0]
    bracket = np.flatnonzero(near_zero.to_numpy()[:-1] * near_zero.to_numpy()[1:] <= 0)
    if len(bracket):
        k = bracket[-1]
        x0, x1 = near_zero.index[k:k + 2]
        y0, y1 = near_zero.iloc[k:k + 2]
        crossing = {"lower_level": x0, "upper_level": x1, "interpolated_level": x0 - y0 * (x1 - x0) / (y1 - y0)}
    else:
        crossing = {"lower_level": np.nan, "upper_level": np.nan, "interpolated_level": np.nan}
    pd.DataFrame([crossing]).to_csv(OUT / "level_crossing.csv", index=False)

    records = pd.concat([pd.read_csv(p) for p in OUT.glob("plan_*.csv")], ignore_index=True)
    if len(records) != len(PLAN_CASES) * len(MONTHS) or records.duplicated(["case", "month"]).any():
        raise ValueError("One solve for every response and 2023 month is needed.")
    counts = records.groupby("case").agg(months=("month", "size"), feasible=("feasible_plan", "sum"),
                                         largest_gap=("relative_gap", "max"), max_seconds=("elapsed_seconds", "max"),
                                         patterns=("patterns", "first"))
    feasible = records.pivot(index="month", columns="case", values="feasible_plan").all(axis=1)
    common = records[records.month.isin(feasible[feasible].index)].copy()
    common["gap"] = common.evaluation - common.projection
    means = common.groupby("case")[["projection", "evaluation", "gap", "design_breach", "eval_breach"]].mean()
    means[["projection", "evaluation", "gap"]] /= 1e6
    means[["design_breach", "eval_breach"]] *= 100
    counts["largest_gap"] *= 100
    means = counts.join(means).reindex(PLAN_CASES)
    means["shared_months"] = int(feasible.sum())
    means.to_csv(OUT / "common_menu.csv")
    text = (
        "# ERCOT 2023 tariff appraisal diagnostics\n\n"
        "Generated by scripts/run_review_ercot.py. The analysis uses 2023 validation loads and the fixed gas-fleet "
        "model. The recorded 2024 evaluation is outside these runs.\n\n"
        "The transfer sensitivities reuse all 36 fixed PPO B tariff sequences with the trial point response. "
        "Level settings are proportional changes applied after the event response on participating load. The "
        "hot High settings scale the High contribution, including its before- and after-event windows, on "
        "out-of-support days while leaving Low at the reference. The reported hot High effect is the residential-load-weighted "
        "in-event response on the scheduled hot High hours. The multipliers are scenarios. Load percentages divide "
        "mean monthly load change by mean monthly baseline residential load. Fuel intervals resample months after "
        "averaging seeds. Positive values are increases.\n\n"
        + md_table(summary, floatfmt="{:.5f}") + "\n\n"
        "The level crossing interpolates two computed values bracketing zero on the listed grid.\n\n"
        + md_table(pd.DataFrame([crossing]), floatfmt="{:.6f}") + "\n\n"
        f"Each monthly planner used the same {records.patterns.iloc[0]} recorded London daily patterns compatible "
        "with the planning grid, same 2023 loads and valuation and the same revenue and grid constraints. "
        "The deterministic matched models use the original ERCOT design ranking and the London event means. "
        "Every schedule is assessed using the transferred trial point response. Projected and evaluated fuel "
        "changes and breach frequencies refer to months with a feasible solution for every design. Breaches "
        "are measured when replaying the whole schedule. Fuel is in million MMBtu per month. These are "
        "descriptive validation-year comparisons with perfect monthly load information.\n\n"
        + md_table(means.reset_index(), floatfmt="{:.3f}") + "\n"
    )
    (ROOT / "docs" / "reports" / "review_ercot2023.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stress", "plans", "report"))
    parser.add_argument("--months", nargs="+", choices=MONTHS, default=list(MONTHS))
    args = parser.parse_args()
    if args.mode == "report":
        report()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ensemble = kernel_arrays()
    train, _ = le.member_split(ensemble.n_members)
    trial, assumed, months = ercot_envs(ensemble, train, S2Settings.load())
    if tuple(months) != MONTHS:
        raise ValueError("Only validation-year loads are allowed.")
    fleet = S4Eval(trial.days)
    point = TrialResponse(point_kernel())
    (stress if args.mode == "stress" else plans)(fleet, assumed, point, args.months)


if __name__ == "__main__":
    main()
