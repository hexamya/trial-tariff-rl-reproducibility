"""Export the Energy Economics manuscript and supplementary tables from study records."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/revision"
ECON = ROOT / "outputs/energy_economics"
LABELS = {"aalami": "Imported linear matrix", "power_matrix": "Power matrix", "matched_bands": "Matched bands",
          "matched_matrix": "Matched matrix", "robust_matched": "Mixed-model MIP",
          "observed_aalami": "Imported, observed menu", "observed_matched_matrix": "Matched matrix, observed",
          "observed_matched_bands": "Matched bands, observed", "trial_point": "Trial point",
          "mip_A": "MIP, trial response", "mip_B": "MIP, imported matrix", "mpc_A": "MPC, trial response",
          "mpc_B": "MPC, imported matrix", "rl_A": "PPO, trial response", "rl_B": "PPO, imported matrix",
          "cpp_quota": "Quota CPP", "cpp_threshold": "Threshold CPP", "ppo_A": "Unpenalised PPO A"}

def plain_number(n, digits=2):
    return "—" if pd.isna(n) else f"{n:.{digits}f}".replace("-", "−")

def interval(lo, hi, digits=2):
    return f"{plain_number(lo, digits)} to {plain_number(hi, digits)}"

def csv(name, folder="archive", key=None):
    return pd.read_csv(OUT / folder / f"{name}.csv", index_col=key)


def table(caption, headers, rows, widths, notes=None):
    return pd.DataFrame(rows, columns=headers)


def event_table():
    path = ROOT / "outputs/lcl_controls_summary.md"
    section = path.read_text(encoding="utf-8").split("## 2. DiD",1)[1]
    records = {}
    for line in section.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] in records:
                break
            records[cells[0]]=cells[1:3]
    labels = {"High":"High event", "Low":"Low event", "High_pre_2h":"High, 2 h before",
              "High_post_0_2h":"High, 0–2 h after", "Low_pre_2h":"Low, 2 h before",
              "Low_post_0_2h":"Low, 0–2 h after"}
    return {"headers":["Event or Normal-price window","All controls, % [95% CI]","Screened controls, % [95% CI]"],
            "rows":[[label,*[v.replace("-","−") for v in records[key]]] for key,label in labels.items()],
            "widths":None,"note":None}

def load():
    return {
        "archive_london": csv("london_gaps", key="comparison"),
        "london_limits": csv("london_limits"), "ercot_gaps": csv("ercot_full_fleet_gaps", key="comparison"),
        "ercot_limits": csv("ercot_limits"), "ercot_reward": csv("ercot_reward_breakdown", key="method"),
        "ercot_operations": csv("ercot_evaluated_operations", key="method"),
        "heat": csv("ercot_heat_surrogate"), "london": csv("comparisons", "london", "response"),
        "schedule": csv("schedule_support", "london", "response"),
        "calibration": csv("calibration", "london", "design response"), "elasticities": csv("elasticities", "london", "band"),
        "stress": csv("stress", "ercot2023", "scenario"),
        "fuel_decomp": csv("fuel_decomposition", "ercot2023", "month"),
        "policy_support": csv("ppo_support", "london"), "sweep": csv("fixed_slope_sweep", "london"),
        "ercot_members": csv("ercot2024_members", "review/uncertainty", "method"),
        "london_members": csv("london_members", "review/uncertainty", "design"),
        "placebo": csv("pretrial_placebo", "review/placebo", ["controls", "term"]),
        "london_replay": csv("planner_replay", "review/london", "plan"),
        "london_fixed": csv("fixed_schedule_scores", "review/london", "plan"),
        "london_clock": csv("high_timing", "review/london", "plan"),
        "london_limits_common": csv("joint_compliance", "review/london", "menu"),
        "transfer": csv("transfer_sensitivity", "review/ercot2023", ["analysis", "setting"]),
        "crossing": csv("level_crossing", "review/ercot2023").iloc[0],
        "ercot_menu": csv("common_menu", "review/ercot2023", "case"),
    }

def tables(data):
    old = event_table()
    pairs = data["archive_london"]
    names = {
        "PPO A": LABELS["rl_A"], "PPO B": LABELS["rl_B"],
        "Monthly MIP B (July checked)": "MIP, imported matrix",
        "Monthly MIP B (original)": "MIP, imported (initial July)",
    }
    london_rows = []
    for method in ["Monthly MIP B (July checked)", "Monthly MIP B (original)", "PPO A", "PPO B"]:
        q = pairs.loc[method]
        london_rows.append([names[method], str(int(q.months)), plain_number(q.projection),
                            plain_number(q.evaluation), interval(q["evaluation lo"], q["evaluation hi"]),
                            plain_number(q["optimism gap"]), interval(q["gap lo"], q["gap hi"])])
    for method, q in data["london"].iterrows():
        if method == "aalami":
            continue
        london_rows.append([LABELS[method], str(int(q["incumbent months"])), plain_number(q["design cut %"]),
                            plain_number(q["evaluation cut %"]), interval(q["evaluation 2.5%"], q["evaluation 97.5%"]),
                            plain_number(q["gap pp"]), interval(q["gap 2.5%"], q["gap 97.5%"])])
    observed_bands = data["london_replay"].loc["observed_matched_bands"]
    observed_members = data["london_members"].loc["observed_matched_bands"]
    matrix_position = next(i for i, row in enumerate(london_rows) if row[0] == LABELS["observed_matched_matrix"])
    london_rows.insert(matrix_position, [LABELS["observed_matched_bands"], str(int(observed_bands["months with feasible design"])),
                        plain_number(observed_bands["design cut %"]), plain_number(observed_bands["evaluation cut %"]),
                        interval(observed_members["month lo"], observed_members["month hi"]),
                        plain_number(observed_bands["appraisal gap pp"]),
                        interval(observed_members["gap month lo"], observed_members["gap month hi"])])
    trial = data["ercot_members"].loc["mip_A"]
    ercot_rows = [[LABELS["mip_A"], "—", plain_number(trial["mean"], 3),
                   interval(trial["month lo"], trial["month hi"], 3), "—", "—"]]
    for method, q in data["ercot_gaps"].iterrows():
        if method == "mpc_B":
            continue
        ercot_rows.append([LABELS[method], plain_number(-q.projection, 3), plain_number(-q.evaluation, 3),
                           interval(-q["evaluation hi"], -q["evaluation lo"], 3), plain_number(q["optimism gap"], 3),
                           interval(q["gap lo"], q["gap hi"], 3)])
    names = ["Design projection", "Reference", "Level −3.2%", "Participation 10%", "Gas 50%", "Hourly gas share"]
    stress = [[key, plain_number(q["load change GWh"], 1), plain_number(q["fuel change million MMBtu"], 3),
               interval(q["fuel 2.5%"], q["fuel 97.5%"], 3), plain_number(q["CO2 change kt"], 1)]
              for key, q in data["stress"].loc[names].iterrows()]
    for name, setting in (("Level", -0.003), ("Level", -0.002), ("Hot High only", 2.0)):
        analysis = "level" if name == "Level" else "hot_high"
        label = f"{name} {plain_number(100 * setting, 1)}%" if name == "Level" else "Hot High only ×2"
        q = data["transfer"].loc[(analysis, setting)]
        stress.append([label, plain_number(q.load_gwh, 1), plain_number(q.fuel_million_mmbtu, 3),
                       interval(q.fuel_lo, q.fuel_hi, 3), plain_number(q.co2_kt, 1)])
    menu = data["ercot_menu"]
    ercot_plan = [[LABELS[name], str(int(q.feasible)), plain_number(q.projection, 3), plain_number(q.evaluation, 3),
                   plain_number(q.gap, 3), plain_number(q.eval_breach, 1)] for name, q in menu.iterrows()]
    return [
        table("Table 1. London event effects relative to unaffected Normal-price half-hours.", old["headers"], old["rows"],
              old["widths"], old["note"]),
        table("Table 2. London daily peak cuts under design and trial-response evaluation.",
              ["Method and response", "Months used", "Design cut (%)", "Evaluated cut (%)", "Evaluation 95% interval", "Gap (pp)", "Gap 95% interval"],
              london_rows, [37, 13, 17, 17, 25, 14, 27],
              "The gap is projected minus evaluated mean daily peak cut. Unmarked rows use monthly MIP. "
              "All displayed planners have a feasible design in each of the twelve months. The two imported matrix MIP entries differ in July."),
        table("Table 3. Fuel changes and appraisal gaps in the ERCOT 2024 reference scenario.",
              ["Method", "Projected change", "Evaluated change", "Evaluation 95% interval", "Gap", "Gap 95% interval"],
              ercot_rows, [27, 23, 23, 34, 16, 27],
              "Units are million MMBtu per month. Positive physical changes are increases from flat-rate load. "
              "Gap is evaluated change minus projection. The 2024 trial-response MIP has only a recorded evaluation in the full fleet. "
              "Intervals in this table resample months. Section S6 gives the response-member intervals."),
        table("Table 4. Selected full-fleet stress tests on fixed 2023 validation schedules.",
              ["Scenario", "Load Δ (GWh)", "Fuel Δ", "Fuel 95% interval", "CO₂ Δ (kt)"],
              stress, [45, 21, 17, 33, 20],
              "Fuel is in million MMBtu per month. Intervals resample months after averaging the three fixed-tariff designs. "
              "The reference uses the trial point response and assigns the load change to gas. The level perturbation is a baseline scenario."),
        table("Table 5. Common-menu monthly planner comparison on ERCOT 2023 loads.",
              ["Design response", "Feasible months", "Projected fuel Δ", "Evaluated fuel Δ", "Gap", "Evaluation breaches (%)"],
              ercot_plan, [33, 19, 24, 24, 15, 28],
              f"Fuel is in million MMBtu per month; positive values are increases. The outcome columns use "
              f"{int(menu.shared_months.iloc[0])} months with feasible plans for all four designs. Evaluation uses the transferred "
              "trial point response. Breaches refer to full-month replay under that response."),
    ]

def supplement_tables(data):
    cal, elast, diag = (data[k] for k in ("calibration", "elasticities", "schedule"))
    limits = data["london_limits"].copy()
    limits = limits.set_index(["method", "world"])
    reward, heat, stress = (data[k] for k in ("ercot_reward", "heat", "stress"))
    calibration = [[LABELS.get(name, name), *(plain_number(n, 3) for n in q)] for name, q in cal.iterrows()]
    diagnostics = [[LABELS[name], str(int(q["incumbents"])), str(int(q["at limit"])),
                    plain_number(q["maximum solver gap %"], 2),
                    plain_number(q["historical active-day patterns %"], 1), plain_number(q["historical event cells %"], 1),
                    str(int(q["long high events"]))] for name, q in diag.iterrows()]
    stress_rows = [[key, plain_number(q["load change GWh"], 1), plain_number(q["allocated gas GWh"], 1),
                    plain_number(q["fuel change million MMBtu"], 3), interval(q["fuel 2.5%"], q["fuel 97.5%"], 3),
                    plain_number(q["CO2 change kt"], 1), str(int(q["months with added fuel"]))] for key, q in stress.iterrows()]
    limit_rows = []
    for key, q in limits.iterrows():
        method, world = key
        limit_rows.append([method.replace("Monthly MIP B", "MIP B").replace("Day-ahead MPC B", "MPC B"),
                           "Design" if world == "self-assessed" else "Evaluation", str(int(q.episodes)),
                           *(plain_number(q[c], 2) for c in ("any limit %", "revenue %", "bill %", "revenue excess pp", "bill excess pp"))])
    reward_rows = [[LABELS[k], *(plain_number(v, 3) for v in q)] for k, q in reward.iterrows()]
    operational = [[LABELS[k], *(plain_number(v, digits) for v, digits in zip(q, [3, 2, 0, 1]))]
                   for k, q in data["ercot_operations"].iterrows()]
    ppo_support = [[q["policy"], q["world"], plain_number(q["exact active days %"], 1),
                    plain_number(q["matched event cells %"], 1), str(int(q["long high events"]))]
                   for _, q in data["policy_support"].iterrows()]
    sweep = [[plain_number(v, digits) for v, digits in zip(q, [2, 2, 3, 1])] for _, q in data["sweep"].iterrows()]
    heat_rows = [[LABELS[q.iloc[0]], *(plain_number(v, 3) for v in q.iloc[1:])] for _, q in heat.iterrows()]
    placebo_rows = [[controls, term, str(int(q.n_hh)), plain_number(q.pct, 2), interval(q.pct_lo, q.pct_hi)]
                    for (controls, term), q in data["placebo"].iterrows()]
    member_rows = [[LABELS[k], plain_number(q["mean"], 3), str(int(q["members above zero"])),
                    interval(q["member min"], q["member max"], 3), interval(q["member lo"], q["member hi"], 3),
                    interval(q["joint lo"], q["joint hi"], 3)] for k, q in data["ercot_members"].iterrows()]
    london_members = [[LABELS[k], plain_number(q["mean"], 3), str(int(q["members above zero"])),
                       interval(q["member min"], q["member max"], 3), interval(q["member lo"], q["member hi"], 3),
                       interval(q["joint lo"], q["joint hi"], 3)] for k, q in data["london_members"].iterrows()]
    fixed_rows = [[LABELS[k], *[plain_number(q[col]) for col in (
        "trial_point", "matched_bands", "matched_matrix", "windows_contribution", "anchor_contribution"
    )]] for k, q in data["london_fixed"].iterrows()]
    menu_solver = [[LABELS[k], str(int(q.months)), str(int(q.feasible)), plain_number(q.largest_gap, 2),
                    str(int(q["patterns"])), plain_number(q.max_seconds, 1)] for k, q in data["ercot_menu"].iterrows()]
    notes_cal = (f"Matched power elasticities at High and Low: {plain_number(elast.at['High','log elasticity'], 4)} and "
                 f"{plain_number(elast.at['Low','log elasticity'], 4)}. The matched matrix has own slopes "
                 f"{plain_number(elast.at['High','matrix own elasticity'],4)} and {plain_number(elast.at['Low','matrix own elasticity'],4)} "
                 f"and a common cross scale {plain_number(elast.at['High','matrix cross scale'],4)}.")
    return [
        table("Table S1. Historical load-weighted means used to compare response models.",
              ["Response model", "High event (%)", "Low event (%)"], calibration, [66, 42, 42], notes_cal),
        table("Table S2. Solver results and historical timing overlap.",
              ["Design response", "Feasible months", "At limit", "Max. solver gap (%)", "Matched active days (%)",
               "Matched event cells (%)", "High >6 h"], diagnostics, [35, 19, 15, 22, 21, 21, 16],
              "Coverage and long events refer to months with a solver incumbent. The imported linear-matrix row is a separate reproduction check."),
        table("Table S3. Full 2023 fixed-tariff stress-test comparisons.",
              ["Scenario", "Load Δ (GWh)", "Gas Δ (GWh)", "Fuel Δ", "Fuel 95% interval", "CO₂ Δ (kt)", "Months with increase"],
              stress_rows, [34, 15, 15, 16, 26, 16, 19],
              "Positive changes are increases. Fuel is in million MMBtu per month. The hourly gas share is a proxy for marginal allocation."),
        table("Table S4. Incidence and magnitude of London constraint breaches.",
              ["Method", "World", "Episodes", "Any (%)", "Revenue (%)", "Bill (%)", "Revenue excess (pp)", "Bill excess (pp)"],
              limit_rows, [31, 22, 14, 15, 17, 14, 20, 17], "Excess includes all episodes, assigning zero in compliant episodes."),
        table("Table S5. ERCOT 2024 reward breakdown at the reference transfer assumption.",
              ["Method", "Fuel cost", "Carbon cost", "Capacity cost", "Reward"], reward_rows,
              [47, 25, 25, 27, 26], "Units are million 2024 US dollars per month. Reward is minus the sum of the three components. "
              "ERCOT MPC uses realised residential shares and hourly marginal fuel and carbon coefficients."),
        table("Table S6. ERCOT 2024 hot-day sensitivities in the reduced model.",
              ["Method", "Hot factor", "Fuel increase (million MMBtu)", "CO₂ increase (kt)", "Revenue violations (%)"],
              heat_rows, [32, 20, 39, 28, 31], "Full fleet output was recorded only at multiplier one. These are conditional reduced-model results."),
        table("Table S7. ERCOT 2024 operating outcomes under the transferred response.",
              ["Method", "Fuel Δ (million MMBtu)", "CO₂ Δ (kt)", "Monthly net peak Δ (MW)", "Revenue breaches (%)"],
              operational, [38, 28, 24, 31, 29], "Positive physical changes are increases. The physical fuel and emissions values are from the full fleet."),
        table("Table S8. Schedule overlap for London PPO policies.",
              ["Policy", "World", "Matched active days (%)", "Matched event cells (%)", "High >6 h"], ppo_support,
              [20, 28, 38, 36, 24], "Counts pool the three seeds over the twelve evaluation months. Trial point uses one fitted response."),
        table("Table S9. London elasticity sweep on the fixed imported-matrix schedules.",
              ["Own elasticity", "Peak cut (%)", "Revenue ratio", "Revenue breaches (%)"], sweep, [32, 35, 37, 46],
              "Only the diagonal of the original elasticity matrix changes. Policies are not reoptimised in this sweep."),
        table("Table S10. London pre-trial placebo with the 2013 tariff calendar shifted back 52 weeks.",
              ["Controls", "Pseudo-event", "Half-hours", "Estimate (%)", "95% interval (%)"], placebo_rows,
              [39, 30, 20, 24, 35], "Intervals combine date-clustered uncertainty and resampling the training households."),
        table("Table S11. Response-member dispersion in ERCOT 2024 gas fuel changes.",
              ["Design", "Mean", "Members >0", "Member range", "Central 95% of members", "Joint 95% interval"], member_rows,
              [32, 15, 18, 28, 29, 29], "Fuel is in million MMBtu per month and positive values are increases. "
              "Member statistics use one yearly average per member. The joint interval also resamples months."),
        table("Table S12. Response-member dispersion in London mean daily peak cuts.",
              ["Design", "Mean (%)", "Members >0", "Member range (%)", "Central 95% of members (%)", "Joint 95% interval (%)"],
              london_members, [33, 16, 18, 26, 30, 28],
              "The peak cut is positive for a reduction. Each comparison uses the full 50-member evaluation panel."),
        table("Table S13. Fixed-schedule London appraisal by response specification.",
              ["Posted plan", "Trial cut (%)", "Bands cut (%)", "Matrix cut (%)", "Window contribution (pp)",
               "Anchor change (pp)"], fixed_rows, [39, 20, 20, 20, 25, 24],
              "Window contribution subtracts the cut after omitting trial-event windows from the complete trial-point cut. "
              "The anchor change compares Normal and flat in the imported matrix with coefficients fixed."),
        table("Table S14. Feasible monthly plans and solve diagnostics in the ERCOT 2023 common-menu comparison.",
              ["Response", "Months", "Feasible", "Max. solver gap (%)", "Patterns", "Max. case time (s)"],
              menu_solver, [38, 18, 18, 31, 18, 27],
              "Case time includes full-month replay and the full-fleet calculation. One binary per day and candidate pattern is used."),
    ]


def economic_tables():
    costs = pd.read_csv(ECON/"cost_components.csv")
    paired = pd.read_csv(ECON/"paired_comparisons.csv")
    bills = pd.read_csv(ECON/"london_bills.csv")
    cost_table = pd.DataFrame([[r.component, plain_number(r.trial), plain_number(r.imported),
                              plain_number(r["mean"]), interval(r.joint_low,r.joint_high)]
                              for _,r in costs.iterrows()], columns=["Cost component","Trial design","Imported design",
                              "Imported minus trial","Joint 95% interval for difference"])
    pair_table = pd.DataFrame([[r.comparison,r.unit, plain_number(r["mean"],3),
                              interval(r.month_low,r.month_high,3),interval(r.joint_low,r.joint_high,3)]
                              for _,r in paired.iterrows()],columns=["Comparison","Unit","Mean","Month-only 95%","Joint 95%"])
    bill_table = pd.DataFrame([
        [("Observed, " if "observed" in r.menu else "Full, ")+r.model.removeprefix("matched_"),
         *[plain_number(r[col],1) for col in ["revenue_breach","segment_breach","individual_p95","upper_tail","upper_tail_no_response"]]]
        for _,r in bills.iterrows()], columns=["Menu and model","Revenue breach (%)","Group bill breach (%)",
            "Individual 95th percentile (%)","Mean of top 5% (%)","Top 5%, unchanged use (%)"])
    return cost_table,pair_table,bill_table


def main():
    folder = ECON/"tables"
    folder.mkdir(parents=True,exist_ok=True)
    data=load()
    old_main=tables(data)
    costs,paired,bills=economic_tables()
    design=pd.read_csv(ECON/"trial_design.csv",dtype=str)
    main_tables=[design,*old_main,costs]
    for prefix,frames in [("",main_tables),("S",[*supplement_tables(data),paired,bills])]:
        for i,frame in enumerate(frames,1):
            frame.to_csv(folder/f"Table_{prefix}{i}.csv",index=False,lineterminator="\n")


if __name__=="__main__":
    main()
