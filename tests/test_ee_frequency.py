"""Regression checks for the third-round descriptive comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_ee_frequency

    return report_ee_frequency


def test_consecutive_active_days_distinguish_timing_and_months(report):
    # Jan 31 to Feb 1 must not enter the denominator.
    h = pd.DataFrame([[1, 0], [0, -1], [1, 0], [0, -1], [0, 0]],
                     index=pd.date_range("2013-01-30", periods=5))
    days = h.to_numpy().copy()
    days[0] = [0, 1]
    assert report.repeated_matches(days, h, 2) == "1/2"
    assert report.repeated_matches(days, h, 2, coarse=True) == "2/2"
    assert report.repeated_matches(days, h, 3) == "1/1"
    days[2] = [0, 0]
    assert report.repeated_matches(days, h, 3) == "0/0"


def test_paired_shortfall_keeps_compliant_episodes(report):
    idx = pd.MultiIndex.from_product([range(12), range(50)], names=["month", "member"])
    bands = pd.DataFrame({"revenue_ratio": .97}, index=idx)
    matrix = bands.copy()
    matrix.iloc[::2, 0] = .96
    rate, amount = report.settlement_contrasts(bands, matrix)
    assert rate[1] == "50.000"
    assert amount[1] == "0.500"
    assert amount[2:] == ["0.000 to 1.000"] * 4
    assert np.isclose(matrix.revenue_ratio.mean(), .965)
    with pytest.raises(ValueError):
        report.settlement_contrasts(bands, matrix.iloc[::-1])
