"""Single numbers for the dashboard. All data in this file are invented."""

import numpy as np
import pandas as pd
import pytest

from bondrisk import data, pricing, summary
from test_data import FIXTURES


def test_largest_difference_from_the_fixing():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    quotes["settlement_date"] = pd.Timestamp("2026-11-24")  # leaves DS0727 with 0.7 years
    ours = pricing.price_table(quotes)["ytm_pct"]
    differences_bp = np.array([9, 0.1, -0.4, 0.2, 0, -0.3, 0.1, 0.2])
    quotes["fixing_yield_pct"] = ours + differences_bp / 100
    count, largest = summary.fixing_difference(quotes)
    assert quotes["series"][0] == "DS0727"
    assert count == 7
    assert largest == pytest.approx(0.4)  # the difference of 9 bp is on the short bond


def test_dip_of_the_forward_rate():
    yearly = pd.DataFrame({
        "years": [1, 2, 3, 4, 5],
        "forward_pct": [np.nan, 5.0, 6.0, 5.4, 5.8],  # changes by +1.0, -0.6 and +0.4
        "reference_pct": [np.nan, 4.0, 4.5, 5.0, 5.2],
    })
    year, smooth = summary.forward_dip(yearly)
    assert year == 4
    before, after = 1.045**3 / 1.04**2, 1.05**4 / 1.045**3  # the years 3 and 4 on the smooth curve
    assert smooth == pytest.approx(100 * (after - before))
    # Without the reference curve in these years nothing is known about it.
    unknown = yearly.assign(reference_pct=[np.nan, np.nan, 4.5, 5.0, 5.2])
    assert np.isnan(summary.forward_dip(unknown)[1])


def test_year_with_the_highest_correlation_is_left_out():
    weeks = pd.DataFrame({
        "date": ["2021-01-08", "2021-06-04", "2021-11-05", "2022-01-07", "2022-06-03",
                 "2022-11-04", "2023-01-06", "2023-06-02", "2023-11-03"],
        "wig20_pct": [1.0, -2.0, 3.0, 5.0, -5.0, 1.0, 2.0, -1.0, 0.5],
        "portfolio_pct": [0.2, 0.1, -0.3, 2.0, -2.0, 0.4, -0.1, 0.3, 0.2],
    })
    by_period = pd.DataFrame({
        "period": ["all weeks", "2021", "2022", "2023", "highest 52 weeks"],
        "correlation": [0.8, -0.7, 0.9, -0.95, 0.99],  # only single years count
    })
    year, rho, band = summary.without_strongest_year(weeks, by_period)
    assert year == 2022
    left = weeks[weeks["date"].str[:4] != "2022"]
    expected = np.corrcoef(left["wig20_pct"], left["portfolio_pct"])[0, 1]
    assert rho == pytest.approx(expected)
    assert band == pytest.approx(2 / np.sqrt(6))


def test_correlations_that_could_be_chance():
    # The band for 52 weeks is 2 / sqrt(52) = 0.27735. The first weeks have no correlation yet.
    rolling = [np.nan, np.nan, 0.5, -0.2773, 0.2774, 0.0, -0.3]
    assert summary.windows_by_chance(pd.DataFrame({"rolling_correlation": rolling})) == (5, 2)


def test_worst_month_starts_21_trading_days_earlier():
    # 25 business days from Monday 5 January 2026, so there are four months.
    yields = pd.DataFrame({"date": pd.bdate_range("2026-01-05", periods=25)})
    results = pd.DataFrame({
        "date": ["2026-02-03", "2026-02-04", "2026-02-05", "2026-02-06"],
        "result": [-10.0, -70.0, 20.0, -30.0],
    })
    assert summary.worst_month(yields, results) == ("2026-01-06", "2026-02-04", -70)


def test_report_on_invented_data(first):
    """Rows that come straight from the input files or from tables of other modules."""
    table = pd.read_csv(first.folder / "summary.csv").set_index("item")
    numbers, dates = table["number"], table["date"]
    assert dates["valuation day"] == "2027-02-04"
    assert dates["settlement day"] == "2027-02-08"
    assert dates["first day of the history"] == "2021-01-04"
    assert dates["later fixing"] == "2027-03-04"

    assert numbers["bonds on the curve"] == len(first.inputs["quotes"]) == 11
    # DS0436 is the longest bond of the portfolio, and DS1135 repays just before it.
    days = (pd.Timestamp("2035-11-25") - pd.Timestamp("2027-02-08")).days
    assert numbers["point before the longest bond"] == pytest.approx(days / 365)
    days = (pd.Timestamp("2036-04-25") - pd.Timestamp("2027-02-08")).days
    assert numbers["last point of the curve"] == pytest.approx(days / 365)

    # Our curve is above the reference one in some years and below it in others.
    ours = pd.read_csv(first.folder / "curve_yearly.csv").set_index("years")["spot_pct"]
    difference = 100 * (ours - first.inputs["reference"]).loc[2:9]
    assert difference.min() < 0 < difference.max()
    assert numbers["first year compared with the reference curve"] == 2
    assert numbers["last year compared with the reference curve"] == 9
    average = numbers["average difference from the reference curve"]
    assert average == pytest.approx(difference.abs().mean(), abs=1e-3)
    largest = numbers["largest difference from the reference curve"]
    assert largest == pytest.approx(difference.abs().max(), abs=1e-3)

    assert numbers["rise of the curve"] == pytest.approx(ours[9] - ours[1], abs=1e-5)

    # The largest fall of the forward rate, found once more from the spot rates.
    grown = {t: (1 + ours[t] / 100) ** t for t in range(1, 10)}
    forward = {t: grown[t] / grown[t - 1] for t in range(2, 10)}
    changes = {t: forward[t] - forward[t - 1] for t in range(3, 10)}
    assert numbers["year of the dip"] == min(changes, key=changes.get)
    assert numbers["reference curve in the year of the dip"] > 0

    # DS0436 was missing on both days of March 2026 and PS1031 only on the first one.
    assert numbers["bonds not quoted in March 2026"] == 2

    unchanged = pd.read_csv(first.folder / "returns.csv").iloc[0]
    after = pd.read_csv(first.folder / "break_even.csv")["modified_duration_after"].iloc[-1]
    room = 100 * unchanged["roll_down"] / unchanged["value"] / after
    assert numbers["room from roll-down"] == pytest.approx(room, abs=1e-5)

    # The one-year result changes its sign between two neighbouring steps of the slider.
    result = pd.read_csv(first.folder / "returns_grid.csv").set_index("shift_pp")["result"]
    zero = numbers["shift with a zero one-year result"]
    assert result[result.index < zero].min() > 0 > result[result.index > zero].max()

    weeks = pd.read_csv(first.folder / "equity.csv")
    assert numbers["year with the highest correlation"] == 2023  # the year with large moves
    left = (weeks["date"].str[:4] != "2023").sum()
    assert numbers["band without this year"] == pytest.approx(2 / left**0.5, abs=1e-6)
    assert numbers["52-week correlations"] == len(weeks) - 51
    inside = weeks["rolling_correlation"].abs() < 0.27735
    assert numbers["52-week correlations by chance"] == inside.sum()
