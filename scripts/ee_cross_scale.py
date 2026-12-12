"""Secondary London checks at a fixed grid of cross scales. Never fits a response."""
from pathlib import Path
import numpy as np
import pandas as pd
import run_revision_london as rl

OUT = rl.OUTPUTS / "ee_revision"
FRACTIONS = (0, .25, .50, .75, .95)  # shares of the bound, strictly below one


def main():
    OUT.mkdir(exist_ok=True)
    inputs = rl.ld.LondonInputs.load()
    trial = inputs.days.period.eq("trial").to_numpy()
    dates = pd.DatetimeIndex(inputs.days.loc[trial, "tday"])
    history, off = rl.schedule_on_grid(dates)
    models = rl.calibrate(inputs, history, trial, rl.TrialResponse(rl.point_kernel()), save=False)
    point = models["matched_matrix"]
    cross = point.cross_only
    base = inputs.baseline[trial]
    means = models["matched_bands"].effects
    a = rl.event_means(cross.effect(history), history, base)
    prices = np.array([rl.tf.PRICE[b] / rl.tf.PRICE[0] - 1 for b in rl.BANDS])
    months = sorted(inputs.days.loc[trial, "month"].unique())
    scores, params, fixed = [], [], []
    events = pd.read_csv(rl.OUTPUTS/"lcl_holdout_events.csv", parse_dates=["start"])
    events = events.loc[events.kernel.eq("screened controls (main)")].copy()
    assert len(events) == 161
    grid = pd.date_range(dates[0]+pd.Timedelta(hours=2), periods=len(dates)*48, freq="30min")
    for fraction in FRACTIONS:
        c = fraction*2*point.cross_scale
        own = (means-c*a)/(100*prices)
        assert (own < 0).all()
        model = rl.MatchedMatrix(cross, c, own)
        effect = model.effect(history)
        np.testing.assert_allclose(rl.event_means(effect, history, base), means)
        if fraction == .5:
            np.testing.assert_allclose(own, point.own_elasticity)
        params.append(dict(fraction=fraction, scale=c, high=own[0], low=own[1], off_grid=off))
        # Score the same observed intervals for all models, including off-grid events.
        on_grid = pd.Series(effect.ravel(), index=grid)
        bands = pd.Series(rl.tf.slot_bands(history).ravel(), index=grid)
        for e in events.itertuples():
            times = pd.date_range(e.start, periods=int(e.duration_h*2), freq="30min")
            expected = 1 if e.band == "High" else -1
            scores.append(dict(fraction=fraction, event=e.event_id, band=e.band, start=e.start,
                               observed=e.observed, kernel=e.predicted, matrix=on_grid.loc[times].mean(),
                               bands=means[0 if expected == 1 else 1], exact=(bands.loc[times] == expected).all()))
        for key, folder in [("bands", rl.OUTPUTS/"revision/review/london"), ("matrix", rl.OUT)]:
            for m in months:
                blocks = pd.read_csv(folder/f"observed_matched_{key}_{m}.csv").to_numpy()
                d = inputs.baseline[inputs.days.month.eq(m)]
                eff = model.effect(blocks)
                peak = 100*(1-(d*(1+eff/100)).max(axis=1)/d.max(axis=1)).mean()
                fixed.append(dict(fraction=fraction, schedule=key, month=m, cut=peak,
                                  revenue=rl.ld.revenue_ratio(blocks,d,eff)))
        models[f"scale{int(fraction*100)}"] = model
    for name, rows in [("parameters",params), ("event_scores",scores), ("fixed",fixed)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv",index=False)
    for fraction in (.25,.75,.95):
        rl.solve_case(f"observed_scale{int(fraction*100)}", inputs, history,
                      rl.TrialResponse(rl.point_kernel()), models, months, 60, out=OUT)


if __name__ == "__main__":
    main()
