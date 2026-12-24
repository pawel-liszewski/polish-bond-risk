"""Scenarios: full valuation on a shifted curve, the estimate and its error, spread to Bunds."""

import numpy as np
import pandas as pd
import pytest

import test_reference as ref
from bondrisk import curve, data, risk, scenarios
from test_data import FIXTURES, local_file
from test_pricing import reference_inputs, whole_years

RISING = [1.0, 30.0], [0.03, 0.06]  # an invented curve that rises with maturity
STEEPENING = scenarios.SCENARIOS["bear steepening"]
FLATTENING = scenarios.SCENARIOS["bear flattening"]


def flat(rate):
    """A curve with the same spot rate for every maturity."""
    return [1.0, 30.0], [rate, rate]


def parallel(change):
    """A shift of all spot rates by the same amount."""
    return [1, 10], [change, change]


def in_percent(result, column):
    return 100 * result[column] / result["value"]


# --- Reference values -------------------------------------------------------------


@pytest.mark.parametrize("dy, expected", ref.PRICE_CHANGES.items())
def test_reference_price_changes(dy, expected):
    result = scenarios.bond_scenario(*whole_years(3), flat(0.06), parallel(dy))
    results = (
        in_percent(result, "change"),
        100 * scenarios.approximate_change(ref.MODIFIED, 0, dy),
        in_percent(result, "estimate"),
    )
    assert results == pytest.approx(expected, abs=0.005)


def test_reference_ten_year_bond_in_march_2026():
    result = scenarios.bond_scenario(*whole_years(10), flat(0.0493), parallel(0.0095))
    after = result["value"] + result["change"]
    assert result["value"] == pytest.approx(ref.MARCH_2026_BEFORE, abs=ref.PRICE_TOL)
    assert after == pytest.approx(ref.MARCH_2026_AFTER, abs=ref.PRICE_TOL)
    assert result["change"] / result["value"] == pytest.approx(ref.MARCH_2026_CHANGE, abs=0.0001)
    # Duration takes away 7.35% and convexity gives back 0.34%.
    assert in_percent(result, "estimate") == pytest.approx(-7.35 + 0.34, abs=0.01)


# --- The shift ------------------------------------------------------------------------


def test_shift_between_and_outside_the_given_maturities():
    shift = [1, 2, 5, 10], [0.002, 0.006, 0.012, 0.007]
    # Halfway from 1 to 2 years, one fifth of the way from 2 to 5 and 40% from 5 to 10.
    between = scenarios.shift_at([1.5, 2.6, 7.0], shift)
    assert between == pytest.approx([0.004, 0.0072, 0.010])
    assert scenarios.shift_at([1, 2, 5, 10], shift) == pytest.approx(shift[1])
    assert scenarios.shift_at([0.2, 12.0], shift) == pytest.approx([0.002, 0.007])


@pytest.mark.parametrize(
    "name, change_bp",
    [
        ("parallel -2 pp", -200),
        ("parallel -1 pp", -100),
        ("parallel +1 pp", 100),
        ("parallel +2 pp", 200),
    ],
)
def test_parallel_scenarios(name, change_bp):
    changes = scenarios.shift_at([0.5, 4.0, 12.0], scenarios.SCENARIOS[name])
    assert 10_000 * changes == pytest.approx([change_bp] * 3)


def test_slope_scenarios():
    years = np.array([0.5, 1, 1.9, 5.5, 10, 12])
    steeper = scenarios.shift_at(years, STEEPENING)
    flatter = scenarios.shift_at(years, FLATTENING)
    # In basis points: 0 up to 1 year, then evenly to 100 at 10 years, and the other way round.
    assert 10_000 * steeper == pytest.approx([0, 0, 10, 50, 100, 100])
    assert 10_000 * flatter == pytest.approx([100, 100, 90, 50, 0, 0])


def test_historical_shift():
    history = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]),
        "y1": [2.0, 9.0, 2.3], "y2": [2.5, 9.0, 3.2], "y5": [3.0, 9.0, 4.5], "y10": [4.0, 9.0, 3.9],
    })
    tenors, changes = scenarios.historical_shift(history, "2026-01-05", "2026-01-07")
    assert tenors == [1, 2, 5, 10]
    assert changes == pytest.approx([0.003, 0.007, 0.015, -0.001])


# --- Full valuation -------------------------------------------------------------------


def test_nothing_changes_without_a_shift():
    result = scenarios.bond_scenario(*whole_years(10), RISING, parallel(0.0))
    del result["value"]
    assert list(result.values()) == pytest.approx([0.0] * len(result), abs=1e-6)


def test_flattening_lowers_a_bond_whose_own_rate_does_not_move():
    # The 10-year rate stays at 5%, but coupons of years 1 to 9 are discounted at higher rates.
    result = scenarios.bond_scenario(*whole_years(10), flat(0.05), FLATTENING)
    coupons = sum(50 / (1.05 + 0.01 * (10 - t) / 9) ** t for t in range(1, 10))
    by_hand = coupons + 1050 / 1.05**10
    assert by_hand == pytest.approx(993.21, abs=ref.PRICE_TOL)
    assert result["value"] == pytest.approx(1000.0)
    assert result["value"] + result["change"] == pytest.approx(by_hand)
    # dy is zero, so the estimate sees no loss. Nearly all of its error comes from dy.
    assert result["estimate"] == 0
    assert result["error"] == pytest.approx(1000 - by_hand)
    assert result["error_from_dy"] == pytest.approx(result["error"], abs=0.01)


# --- Error of the estimate --------------------------------------------------------------


def test_error_of_a_two_year_bond_worked_out_by_hand():
    # The bond costs 1000 PLN at 5%. Only the 2-year rate rises, by 1 percentage point.
    result = scenarios.bond_scenario(*whole_years(2), flat(0.05), ([1, 2], [0.0, 0.01]))
    change = 50 / 1.05 + 1050 / 1.06**2 - 1000
    modified = (1 * 50 / 1.05 + 2 * 1050 / 1.05**2) / 1000 / 1.05
    convexity = (1 * 2 * 50 / 1.05**3 + 2 * 3 * 1050 / 1.05**4) / 1000
    # The new yield solves 1050 x^2 + 50 x = price, where x = 1 / (1 + y).
    x = (-50 + (50**2 + 4 * 1050 * (1000 + change)) ** 0.5) / (2 * 1050)
    ytm_change = 1 / x - 1.05

    def estimate(dy):
        return 1000 * (-modified * dy + convexity * dy**2 / 2)

    assert result["change"] == pytest.approx(change)
    assert result["estimate"] == pytest.approx(estimate(0.01))
    assert result["ytm_change_bp"] == pytest.approx(10_000 * ytm_change, abs=1e-4)
    from_dy, from_formula = estimate(0.01) - estimate(ytm_change), estimate(ytm_change) - change
    assert result["error_from_dy"] == pytest.approx(from_dy, abs=1e-6)
    assert result["error_from_formula"] == pytest.approx(from_formula, abs=1e-6)


@pytest.mark.parametrize(
    "flows, spot_curve, shift",
    [
        (([7.0], [1000.0]), RISING, STEEPENING),  # one payment: its rate is the yield
        (whole_years(10), flat(0.05), parallel(0.02)),  # every payment has the same rate
    ],
)
def test_error_comes_from_the_formula_when_dy_is_the_change_in_yield(flows, spot_curve, shift):
    result = scenarios.bond_scenario(*flows, spot_curve, shift)
    assert result["ytm_change_bp"] == pytest.approx(result["dy_bp"], abs=1e-6)
    assert result["error_from_dy"] == pytest.approx(0, abs=1e-6)
    # Higher yields bend the price curve less, so the estimate of a loss is slightly too small.
    assert result["error"] == pytest.approx(result["error_from_formula"], abs=1e-6)
    assert 0 < result["error"] < 0.03 * abs(result["change"])


@pytest.mark.parametrize("shift, sign", [(STEEPENING, -1), (FLATTENING, 1)])
def test_error_from_dy_when_the_slope_changes(shift, sign):
    # Steepening: coupons move less than the last payment, so the estimated loss is too large.
    # Flattening: coupons move more, so it is too small.
    result = scenarios.bond_scenario(*whole_years(9), RISING, shift)
    assert result["change"] < 0
    assert sign * result["error_from_dy"] > 10 * abs(result["error_from_formula"])


# --- Portfolio ------------------------------------------------------------------------


def sample_inputs():
    """Sample portfolio with different quantities, sample quotes and the curve built from them."""
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    portfolio = data.load_portfolio()
    portfolio["quantity"] = [300, 50, 100, 20, 10, 200]
    return portfolio, quotes, curve.bootstrap(curve.quoted_bonds(quotes))


def test_scenario_table_multiplies_by_the_quantity():
    portfolio, quotes, spot_curve = sample_inputs()
    table = scenarios.scenario_table(portfolio, quotes, spot_curve, scenarios.SCENARIOS)
    assert table["scenario"].unique().tolist() == list(scenarios.SCENARIOS)
    assert table["series"].tolist() == portfolio["series"].tolist() * len(scenarios.SCENARIOS)

    # Prices written out again: nodes of the curve plus the shift, for every single payment.
    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes)))
    held = portfolio.set_index("series")["quantity"]
    for row in table.itertuples():
        times, amounts, dirty = payments[row.series]
        rates = np.interp(times, *spot_curve) + np.interp(times, *scenarios.SCENARIOS[row.scenario])
        after = sum(cash / (1 + rate) ** t for t, cash, rate in zip(times, amounts, rates))
        assert row.value == pytest.approx(held[row.series] * dirty)
        assert row.change == pytest.approx(held[row.series] * (after - dirty))
        assert row.change_pct == pytest.approx(100 * (after / dirty - 1))
        assert row.dy_bp == pytest.approx(10_000 * (rates[-1] - np.interp(times[-1], *spot_curve)))
        assert row.error == pytest.approx(row.estimate - row.change)
        assert row.error == pytest.approx(row.error_from_dy + row.error_from_formula)


def test_portfolio_totals_add_up():
    table = pd.DataFrame({
        "scenario": ["up", "up", "down", "down"], "value": [100.0, 300.0] * 2,
        "change": [-2.0, -18.0, 3.0, 17.0], "estimate": [-3.0, -18.0, 2.0, 15.0],
        "error": [-1.0, 0.0, -1.0, -2.0], "error_from_dy": [-1.5, 0.0, 0.0, -1.0],
        "error_from_formula": [0.5, 0.0, -1.0, -1.0],
    })
    totals = scenarios.portfolio_totals(table).set_index("scenario")
    assert totals.index.tolist() == ["up", "down"]
    assert totals.loc["up"].tolist() == [400, -20, -5, -21, -1, -1.5, 0.5]
    assert totals.loc["down"].tolist() == [400, 20, 5, 17, -3, -1, -2]


def test_one_basis_point_costs_the_dv01():
    # DV01 moves yields to maturity, a scenario moves spot rates. For a small move of the whole
    # curve both give almost the same loss.
    portfolio, quotes, spot_curve = sample_inputs()
    table = scenarios.scenario_table(portfolio, quotes, spot_curve, {"+1 bp": parallel(0.0001)})
    dv01 = risk.risk_table(portfolio, quotes)["position_dv01"]
    assert -table["change"].to_numpy() == pytest.approx(dv01.to_numpy(), rel=0.01)


def test_unquoted_bond_is_rejected():
    portfolio, quotes, spot_curve = sample_inputs()
    with pytest.raises(ValueError, match="WS0429"):
        scenarios.scenario_table(
            portfolio, quotes[quotes["series"] != "WS0429"], spot_curve, scenarios.SCENARIOS
        )


# --- Shifts in small steps ----------------------------------------------------------------


def test_grid_of_the_reference_bond():
    # 100 bonds on a flat curve at 6%: spot rates and the yield move by the same amount.
    table = scenarios.grid_table(*reference_inputs(), flat(0.06))
    assert table["shift_pp"].unique().tolist() == [quarter / 4 for quarter in range(-12, 13)]
    bond = table[table["series"] == "PS0128"].set_index("shift_pp")
    tolerance = 100 * ref.PRICE_TOL
    assert bond.loc[1, "value"] + bond.loc[1, "change"] == pytest.approx(
        100 * ref.PRICE_AT_7, abs=tolerance
    )
    assert bond.loc[-1, "value"] + bond.loc[-1, "change"] == pytest.approx(
        100 * ref.PRICE_AT_5, abs=tolerance
    )
    assert bond.loc[0, ["change", "from_duration", "from_convexity"]].tolist() == [0, 0, 0]

    value = 100 * ref.PRICE_AT_6
    for shift in (1, 0.25, -2.75):
        by_duration = -value * ref.MODIFIED * shift / 100
        by_convexity = value * ref.CONVEXITY / 2 * (shift / 100) ** 2
        assert bond.loc[shift, "from_duration"] == pytest.approx(by_duration, rel=1e-4)
        assert bond.loc[shift, "from_convexity"] == pytest.approx(by_convexity, rel=1e-4)
        # A move in the other direction changes the sign of the first part only.
        assert bond.loc[-shift, "from_duration"] == pytest.approx(-by_duration, rel=1e-4)
        assert bond.loc[-shift, "from_convexity"] == pytest.approx(by_convexity, rel=1e-4)


def test_grid_adds_up_to_the_portfolio_in_every_step():
    portfolio, quotes, spot_curve = sample_inputs()
    table = scenarios.grid_table(portfolio, quotes, spot_curve)
    # The whole portfolio as one large bond with all payments of the six bonds.
    held = dict(zip(portfolio["series"], portfolio["quantity"]))
    payments = zip(quotes["series"], curve.quoted_bonds(quotes))
    flows = [(t, held[name] * cash) for name, (times, amounts, _) in payments if name in held
             for t, cash in zip(times, amounts)]

    def value(shift):
        return sum(cash / (1 + np.interp(t, *spot_curve) + shift) ** t for t, cash in flows)

    steps = table.groupby("shift_pp")
    assert len(steps) == 25
    for shift, step in steps:
        whole = step[step["series"] == "PORTFOLIO"].iloc[0]
        bonds = step[step["series"] != "PORTFOLIO"]
        assert bonds["series"].tolist() == portfolio["series"].tolist()
        for column in ("value", "change", "from_duration", "from_convexity"):
            assert bonds[column].sum() == pytest.approx(whole[column], abs=1e-6)
        assert whole["value"] == pytest.approx(value(0), abs=1e-4)
        assert whole["change"] == pytest.approx(value(shift / 100) - value(0), abs=1e-4)
        assert whole["change_pct"] == pytest.approx(100 * whole["change"] / whole["value"])


def test_grid_agrees_with_the_scenarios():
    portfolio, quotes, spot_curve = sample_inputs()
    grid = scenarios.grid_table(portfolio, quotes, spot_curve).set_index(["shift_pp", "series"])
    table = scenarios.scenario_table(portfolio, quotes, spot_curve, scenarios.SCENARIOS)
    totals = scenarios.portfolio_totals(table).assign(series="PORTFOLIO")
    for row in pd.concat([table, totals]).itertuples():
        if row.scenario.startswith("parallel"):
            step = grid.loc[(float(row.scenario.split()[1]), row.series)]
            assert step["change"] == pytest.approx(row.change)
            assert step["change_pct"] == pytest.approx(row.change_pct)
            assert step["from_duration"] + step["from_convexity"] == pytest.approx(row.estimate)


# --- Spread to German Bunds -------------------------------------------------------------


@pytest.mark.parametrize(
    "polish, bund, before, after, changes",
    [
        # Almost the whole rise in the Polish yield is shared with Germany.
        ((5.41, 6.35), (2.61, 3.47), 280, 288, (94, 86, 8)),
        ((5.5, 6.0), (2.9, 3.3), 260, 270, (50, 40, 10)),
        # The Bund yield falls, so the Polish part is larger than the whole move.
        ((6.0, 6.1), (3.2, 3.0), 280, 310, (10, -20, 30)),
    ],
)
def test_split_of_a_move(polish, bund, before, after, changes):
    move = scenarios.split_move(polish, bund)
    assert list(move.values()) == pytest.approx([before, after, *changes])
    assert move["polish_change_bp"] == pytest.approx(
        move["bund_change_bp"] + move["spread_change_bp"]
    )


def test_spread_table_uses_both_days_of_march_2026():
    yields_pl = data.load_yields(FIXTURES / "yields_pl_sample.csv", data.PL_TENORS)
    yields_de = data.load_yields(FIXTURES / "yields_de_sample.csv", ["y10"])
    table = scenarios.spread_table(yields_pl, yields_de, [5.0, 5.5])
    start, end = (yields_de.set_index("date")["y10"][day] for day in ("2026-02-27", "2026-03-31"))
    spot = yields_pl.set_index("date")["y10"]
    assert table["polish_change_bp"].tolist() == pytest.approx(
        [50, 100 * (spot["2026-03-31"] - spot["2026-02-27"])]
    )
    assert table["bund_change_bp"].tolist() == pytest.approx([100 * (end - start)] * 2)
    assert table["spread_before_bp"][0] == pytest.approx(100 * (5.0 - start))


# --- Real data ------------------------------------------------------------------------


def march_2026_shift():
    history = data.load_yields(local_file("yields_pl.csv"), data.PL_TENORS)
    return scenarios.historical_shift(history, *scenarios.MARCH_2026)


def test_real_split_of_march_2026():
    source = local_file("yields.json")
    yields_pl = data.load_yields(local_file("yields_pl.csv"), data.PL_TENORS)
    yields_de = data.load_yields(local_file("yields_de.csv"), ["y10"])
    bond = [
        data.load_bond_yield(scenarios.SPREAD_BOND, day, source) for day in scenarios.MARCH_2026
    ]
    table = scenarios.spread_table(yields_pl, yields_de, bond)
    changes = table[["polish_change_bp", "bund_change_bp", "spread_change_bp"]]
    expected = [ref.MARCH_2026_POLAND, ref.MARCH_2026_GERMANY, ref.MARCH_2026_SPREAD]
    assert changes.iloc[0].tolist() == pytest.approx(expected, abs=0.5)
    # The control with the spot rate gives the same picture.
    assert changes.iloc[1].tolist() == pytest.approx(expected, abs=2)


@pytest.mark.parametrize(
    "series, years", [("DS0727", 1.4), ("WS0428", 2.2), ("PS0131", 4.9), ("DS1035", 9.7)]
)
def test_real_march_2026_shift_agrees_with_single_bonds(series, years):
    # Yields of real bonds at the fixing rose by about as much as the scenario says. The curve is
    # known to differ from the fixing by up to 11 bp.
    source = local_file("yields.json")
    before, after = (data.load_bond_yield(series, day, source) for day in scenarios.MARCH_2026)
    shift_bp = 10_000 * scenarios.shift_at(years, march_2026_shift())
    assert shift_bp == pytest.approx(100 * (after - before), abs=10)


def test_real_portfolio():
    quotes = data.load_quotes(local_file("quotes.csv"))
    portfolio = data.load_portfolio()
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    cases = scenarios.SCENARIOS | {"March 2026": march_2026_shift()}
    table = scenarios.scenario_table(portfolio, quotes, spot_curve, cases)
    totals = scenarios.portfolio_totals(table).set_index("scenario")
    # Every scenario starts from the market value of the portfolio.
    value = risk.risk_table(portfolio, quotes)["value"].sum()
    assert totals["value"].to_numpy() == pytest.approx(value, abs=ref.PRICE_TOL)
    # Lower rates help and higher rates hurt, but a fall helps more than an equal rise hurts.
    change = totals["change"]
    assert change["parallel -2 pp"] > -change["parallel +2 pp"] > 0
    assert change["parallel -1 pp"] > -change["parallel +1 pp"] > 0
    # March 2026 was close to a parallel move of about 1 percentage point.
    assert change["March 2026"] == pytest.approx(change["parallel +1 pp"], rel=0.1)
    # With the actual change in yield, the estimate is within 0.5% of the full valuation.
    assert (totals["error_from_formula"].abs() < 0.005 * change.abs()).all()
