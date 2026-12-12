# Replication materials for Energy Economics

**When tariff models agree on average demand response but disagree on peak relief: Evidence from Low Carbon London and implications for gas use**

Hesam Jafari and Hadi Sahebi

## Reproduce the article from the recorded study outcomes

Extract this archive into an empty directory. Run the following commands from that directory with Python 3.13 and the supplied dependency versions. The six report commands need no upstream downloads, solver or trained policy. The inputs are aggregated trial contrasts, event summaries and recorded model evaluations. No individual meter readings are redistributed.

    python -m pip install -r requirements-figures.txt
    python scripts/report_tariff_economics.py
    python scripts/export_tariff_tables.py
    python scripts/ee_secondary_tables.py
    python scripts/report_ee_frequency.py
    python scripts/report_calendar_checks.py
    python scripts/report_mechanism.py

The first five commands reconstruct the earlier study outputs as intermediate files. The sixth assembles the definitive Tables 1–7 and S1–S29 in outputs/ee_revised/tables and Figures 1–7 and S1 in outputs/ee_revised. Use this numbering throughout. The first two commands generate the original tables and fleet figures. The third updates the secondary analyses, the fourth calculates frequency comparisons and the fifth checks weights and joint compliance. The last command adds the London discount decomposition, fixed-price comparisons and historical evening test. SHA256SUMS and ARCHIVED-RESULTS.sha256 cover the two archives. expected_tables.sha256 covers the 36 regenerated CSV files.

## Re-estimate from public upstream sources

Version 1.1.0 includes the base software and archived inputs from [version 1.0.0](https://doi.org/10.5281/zenodo.24483202). Extract just the two 1.1.0 ZIP files into a common directory. For upstream reconstruction, follow the main README and retain the dataset attributions. The software licence is in LICENSE.

The London meter panel and price calendar come from the London Datastore. The manuscript cites the trial, data and valuation sources. The Texas analysis uses ERCOT hourly system load and generation, residential load estimated with ResStock and EIA-861, and a temperature-adjusted non-CHP gas fleet based on EPA CEMS, EIA and NOAA. The versioned base release provides fitted household responses and the 2024 policy evaluation records. Keep those episodes fixed when reproducing the reported comparison. A new time-limited monthly optimisation can select a different feasible solution. [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d)

Paths in the following tables are relative to the extraction directory. For compactness, `R/` denotes `outputs/revision/`, `V/` denotes `outputs/revision/review/`, and `E/` denotes `outputs/energy_economics/`. Commands shown as script names are invoked with `python scripts/<name>`. The map distinguishes report-only commands from commands that fit models or generate schedules.

## Main article

| Item | Source used for the published values | Reconstruction |
| --- | --- | --- |
| Table 1 | `E/trial_design.csv`, study design, prices, meter coverage, holdout and event counts | `audit_lcl_schedule.py`, `build_lcl_panel.py`, `build_lcl_split.py`, `check_lcl_controls.py`, `check_lcl_holdout.py` and `build_london_env.py` supply the upstream counts, tariffs and planning grid. The data README gives the download steps. |
| Table 2 | First coefficient table under section 2 of `outputs/lcl_controls_summary.md`. Columns give the all-controls and q99 fits. | `estimate_lcl_did.py` and `check_lcl_controls.py` after the household split. The quick exporter reads the supplied aggregate. |
| Table 3 | S20, S21 and S24 | Assemble four rows from active counts, peak reductions and revenue diagnostics. |
| Table 4 | score.csv | Score each schedule twice with all prices held fixed. |
| Figure 4 | contributions.csv | Pair by month and member, aggregate over day types and resample as for S22. |
| Table S26 | `R/archive/london_gaps.csv`, `R/london/comparisons.csv`, `V/london/planner_replay.csv`, `V/uncertainty/london_members.csv` | `report_revision_archive.py`, `run_revision_london.py --report`, `report_review_london.py`, `report_review_members.py`. The imported MIP rows distinguish the two July solutions. |
| Table 5 | `R/archive/ercot_full_fleet_gaps.csv`, `V/uncertainty/ercot2024_members.csv` | `report_revision_archive.py` and `report_review_members.py`, using recorded 2024 episodes. The original archive defines saving as positive. The table defines a fuel increase as positive. |
| Table 7 | `outputs/test2024/mip_A.parquet`, `mip_B.parquet` → `E/cost_components.csv` | `report_tariff_economics.py` filters the reference transfer, aligns month and member, verifies fuel plus carbon plus capacity equals minus reward, then resamples paired costs. |
| Table S3 (selection) | `R/ercot2023/stress.csv` and `V/ercot2023/transfer_sensitivity.csv` | `run_revision_ercot.py --report` and `run_review_ercot.py report`. Sensitivities replay the three recorded tariffs on 2023 loads. |
| Table 6 | `V/ercot2023/common_menu.csv` | `run_review_ercot.py report` aggregates the accompanying monthly plan records. `run_review_ercot.py plans` solves on the 2023 validation loads when rebuilding from upstream inputs. |
| Figure 1 | The documented trial, design and evaluation protocol | `report_mechanism` draws the schematic. |
| Figure 2 | `outputs/lcl_holdout_events.csv`, 161 observations under each control specification | `study_figures` plots the event-level predictions and observations. `check_lcl_holdout.py` is the original reserved-household procedure. |
| Figure 3 | London paired outcomes from Table S22 | `plot_contrasts` in `report_ee_frequency.py` produces the revised figure. The main figure shows matrix minus bands on both axes. Table S22 retains its original labels. |
| Figure 5 | Same sources as Table 5 | `fuel_plot` in `report_tariff_economics.py`. Bars show the joint month-and-response interval for evaluation. The trial MIP's unavailable projection is left empty. |
| Figure 6 | `R/ercot2023/stress.csv`, `V/ercot2023/transfer_sensitivity.csv`, `V/ercot2023/level_crossing.csv` | `stress_plots` in `report_tariff_economics.py`. The baseline bracket uses the horizontal load-change scale. |

## Supplement

| Item | Source | Upstream program or calculation |
| --- | --- | --- |
| Table S1 | `R/london/calibration.csv`, `R/london/elasticities.csv` | Run `run_revision_london.py` without arguments with the London inputs to generate the calibration. Its `--report` mode reads the recorded values. |
| Table S2 | `R/london/schedule_support.csv` | `run_revision_london.py --report` summarises solver records and event support. |
| Table S3 | `R/ercot2023/stress.csv` | `run_revision_ercot.py --report`, all original fixed-schedule scenarios. |
| Table S4 | `R/archive/london_limits.csv` | `report_revision_archive.py`, London revenue and group bill breaches in the design and evaluation worlds. |
| Table S5 | `R/archive/ercot_reward_breakdown.csv` | `report_revision_archive.py`, mean reduced-model costs and reward. |
| Table S6 | `R/archive/ercot_heat_surrogate.csv` | `report_revision_archive.py`, paired multipliers in the recorded reduced-model scenarios. |
| Table S7 | `R/archive/ercot_evaluated_operations.csv` | `report_revision_archive.py`, full-fleet fuel, emissions, net-load peak and revenue breaches. |
| Table S8 | `R/london/ppo_support.csv` | `run_revision_london.py --schedule-checks` measures overlap with the trial calendar. |
| Table S9 | `R/london/fixed_slope_sweep.csv` | `run_revision_london.py --schedule-checks` replays the fixed imported design across elasticity slopes. |
| Table S10 | `V/placebo/pretrial_placebo.csv` | `check_lcl_calendar_placebo.py` with the training panel and 52-week calendar shift. |
| Table S11 | `V/uncertainty/ercot2024_members.csv` | `report_review_members.py`, reference fuel in recorded 2024 evaluations. |
| Table S12 | `V/uncertainty/london_members.csv` | `report_review_members.py`, London peak cuts across the 50 evaluation members. |
| Table S13 | `V/london/fixed_schedule_scores.csv`, `high_timing.csv` | `report_review_london.py`, models exchanged on a fixed tariff and High timing measured. |
| Table S14 | `V/ercot2023/common_menu.csv` and `plan_*_2023-*.csv` in that directory | `run_review_ercot.py report`, solver records on the common menu. |
| Table S15 | `R/london/{matched_bands,matched_matrix,observed_matched_matrix}_2013-*.parquet`, `V/london/observed_matched_bands_2013-*.parquet`, `outputs/test2024/mip_{A,B}.parquet` | `paired_tables` in `report_tariff_economics.py` writes `E/paired_comparisons.csv` with separate joint and month-only intervals. The fourth report adds two rows using `outputs/ee_revision/cut_differences.csv`. |
| Table S16 | The London month–member files in the preceding row | `paired_tables` writes `E/london_bills.csv`. Rates refer to 600 evaluations per design. Household tail summaries are calculated within each episode before averaging. |
| Figure S1 | Section 4 of `outputs/dispatch_validation.md`, adjacent-hour CEMS and configuration C model slopes by gas-output quintile | `heat_rate_plot` in `report_tariff_economics.py` plots the recorded tables at their published precision and writes `E/heat_rate_bins.csv`. `validate_dispatch.py --year 2024` reconstructs the original estimates from the baseline fleet inputs. |
| Figure 7 | `R/ercot2023/stress.csv` and `V/ercot2023/transfer_sensitivity.csv` | `stress_plots` in `report_tariff_economics.py` plots the selected fixed-schedule results and month intervals. |

Additional reported quantities follow the same records. The net-energy and load-shape components use `R/ercot2023/fuel_decomposition.csv` from `run_revision_ercot.py --report`. The jointly compliant London subset is in `V/london/joint_compliance.csv`. The 2023 baseline interpolation is in `V/ercot2023/level_crossing.csv`. The historical household calibration and within-band correlations follow from `outputs/lcl_holdout_events.csv`. The original fold-based kernel selection, temperature support and supply calibration are documented by `estimate_lcl_kernel.py`, `build_ercot_env.py` and `run_s4.py` in the versioned base release.

## Secondary analyses for the revision

The report-only commands use only records in this bundle. The table checksums refer to the final set of 32 CSV files. The S2 row for the observed bands design uses the companion run. The fixed-calendar percentiles and the July–August share of capacity value appear in the third command's output.

- Sections 4 and 6 and the cut rows of S15 use `outputs/ee_revision/cut_differences.csv`, calculated from the same matched monthly episodes used for S15.
- Section S2 uses `outputs/ee_revision/weeks.csv`, computed from the four matched tariff schedules in the London revision directories. The audit counts days with both bands over complete ISO weeks.
- Table S17 uses archived revenue ratios for the two matched London observed-menu schedules and the two ERCOT monthly plans at the reference multiplier.
- Table S18 uses `outputs/ee_revision/event_scores.csv`. The trial contrasts and frozen predictions come from the screened group in `outputs/lcl_holdout_events.csv`. The historical calendar is mapped to the three-hour tariff grid for the matrix. The grid-agreement subset requires the original band on each event half-hour.
- Table S19 uses `outputs/ee_revision/parameters.csv`, `fixed.csv`, the original matched observed-menu episodes, and the 36 new monthly files labelled observed_scale25, observed_scale75 and observed_scale95. Each suffix is a percentage of the admissible bound. The 50% and 0% rows reuse the archived matrix and price-band plans. The fixed-schedule columns average monthly means with equal weights.
- For upstream reconstruction, prepare the original London inputs and saved schedules following the earlier instructions, then run `python scripts/ee_cross_scale.py`. It generates the event predictions and fixed replays and only solves new London months if their parquet files are absent. Use a separate reconstruction directory with the scale-specific monthly records left out to repeat those solves. The original household coefficients and 2024 ERCOT test remain fixed.

## London active-day analysis

Use `python scripts/report_ee_frequency.py` after the other three reports. No new estimation or planning is required to recover the tables. All new input records are in `outputs/ee_round2/runs/`. The historical file contains posted price bands, with one row per tariff day. No individual consumption observations are included.

- S20 uses the archived observed-menu schedules for S15, the historical grid and the two additional sets of monthly schedules. Windows stay inside the month being assessed. Exact matching searches the historical calendar for the same consecutive daily patterns. Active pairs require events on both days. The bands-only check retains the presence of High and Low each day and discards their timing. The last row conditions on at least two active days in each triple.
- S16 adds the two capped plans using the same within-episode bill tail summaries as the original plans. S25 pairs the two capped plans by month and member before sampling. It reports matrix minus bands in incidence below 97% and mean positive distance below that floor including zeros, in percentage points. The calendar draws are identical to those in S22.
- S21 and S24 use the same original monthly evaluations as S16 and the two capped sets of monthly parquet files. The fourth report writes solver status, cap and usage to `solver.csv` and paired monthly data to `monthly.csv` in `outputs/ee_round2/`.
- S22 and Figure 3 use matched evaluation and design records for all four plans. The report pairs months and members, samples circular calendar blocks and preserves one common response draw per resampled year. Seed 20261124 and 10,000 replicates apply throughout. The change in gap differences is calculated draw by draw.
- S23 compares the original bands plan with each positive-scale schedule using the same records as S19. The report also prints revenue cross-tabulations and feasibility checks on the fixed schedules.

To reconstruct the optimisation from upstream inputs, overlay this bundle on the versioned base project as described above. The included `src/ttrl/s3/mip.py` adds the optional active-day constraint. After preparing the London inputs, tariff workbook and frozen response files, run `python scripts/ee_frequency.py --out outputs/ee_round2/new_solves` to solve the 24 London problems in a separate directory. The analysis uses a time limit of 120 seconds per month and a relative gap of 0.1%. The two matched responses and the existing 50 evaluation members remain fixed. Alternate incumbents may differ. The archived 2024 evaluations remain unchanged.

## Additional London checks

The last report reads outputs/ee_revised/inputs. Table S27 uses peaks.csv and Table S28 uses contributions.csv. Table S29 uses evenings.csv. The report also prints shared dates from overlap.csv and revenue compliance across both schedules and scorers from score.csv. All quantities come from aggregate records. The plotted intervals use seed 20261124, 10,000 draws, circular month blocks and a shared member within a draw.

For an optional upstream audit, use the full base environment, processed London inputs and saved schedules. From the extraction root run python scripts/derive_london.py and python scripts/evening_check.py before the last report. The first script checks the 48 design projections and all 2,400 stored evaluations. The second requires the original London panel, split and calendar and uses training households only. These steps rebuild the aggregate inputs. The six report commands above require no household records. Do not repeat the reserved evaluations.
