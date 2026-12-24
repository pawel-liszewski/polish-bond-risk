"""One-year result: its four sources, and the rise in yields that brings it to zero."""

import numpy as np
import pandas as pd
import pytest

import test_reference as ref
from bondrisk import curve, data, pricing, returns, risk, scenarios
from test_data import local_file
from test_pricing import reference_inputs, whole_years
from test_scenarios import (
    FLATTENING, RISING, STEEPENING, flat, march_2026_shift, parallel, sample_inputs,
)

SOURCES = ["coupon", "pull_to_par", "roll_down", "yield_change"]
SHIFTS = returns.UNCHANGED | scenarios.SCENARIOS

# A bond that pays 60 PLN a year, first after 0.4 years, and matures after 3.4 years
UNEVEN = np.array([0.4, 1.4, 2.4, 3.4]), np.array([60.0, 60.0, 60.0, 1060.0])


def curve_for_reference_bond(two_year_rate):
    """A curve with a given rate up to 2 years on which the 3-year bond still yields 6%."""
    rest = ref.price(3, 0.06) - sum(50 / (1 + two_year_rate) ** t for t in (1, 2))
    return [1.0, 2.0, 3.0], [two_year_rate, two_year_rate, (1050 / rest) ** (1 / 3) - 1]


def sources(result):
    return [result[name] for name in SOURCES]


# --- Reference values -------------------------------------------------------------


def test_reference_sources_when_the_curve_rises():
    spot_curve = curve_for_reference_bond(0.055)
    result = returns.one_year_result(*whole_years(3), spot_curve, parallel(0.01))
    assert result["value"] == pytest.approx(ref.PRICE_AT_6, abs=ref.PRICE_TOL)
    assert sources(result) == pytest.approx(ref.RETURN_SOURCES, abs=ref.PRICE_TOL)
    assert result["result"] == pytest.approx(ref.RETURN_TOTAL, abs=ref.PRICE_TOL)
    assert result["result"] / result["value"] == pytest.approx(0.0508, abs=0.00005)
    yields = [result[name] for name in ("ytm_pct", "ytm_rolled_pct", "ytm_after_pct")]
    assert yields == pytest.approx([6.0, 5.5, 6.5])


def test_reference_result_when_the_curve_does_not_move():
    spot_curve = curve_for_reference_bond(0.055)
    result = returns.one_year_result(*whole_years(3), spot_curve, parallel(0.0))
    assert result["yield_change"] == 0
    assert result["result"] == pytest.approx(ref.RETURN_CURVE_UNCHANGED, abs=ref.PRICE_TOL)
    assert result["result"] / result["value"] == pytest.approx(0.0694, abs=0.00005)


def test_reference_return_when_the_yield_rises_to_7():
    # On a flat curve every maturity has the same rate, so there is no roll-down.
    result = returns.one_year_result(*whole_years(3), flat(0.06), parallel(0.01))
    assert result["roll_down"] == pytest.approx(0, abs=1e-9)
    returned = result["result"] / result["value"]
    assert returned == pytest.approx(ref.RETURN_1Y_YIELD_TO_7, abs=1e-6)


@pytest.mark.parametrize(
    "two_year_rate, shift, expected, result_pct",
    [
        # The curve falls after the purchase, so the last source is a gain.
        (0.055, -0.005, (50.00, 8.40, 9.10, 9.23), 7.88),
        # A falling curve: roll-down is a loss. The yield ends where it started, at 6%, so the
        # last two sources cancel out and the return is the yield to maturity.
        (0.064, -0.004, (50.00, 8.40, -7.19, 7.19), 6.00),
    ],
)
def test_sources_can_be_gains_or_losses(two_year_rate, shift, expected, result_pct):
    spot_curve = curve_for_reference_bond(two_year_rate)
    result = returns.one_year_result(*whole_years(3), spot_curve, parallel(shift))
    assert sources(result) == pytest.approx(expected, abs=ref.PRICE_TOL)
    assert 100 * result["result"] / result["value"] == pytest.approx(result_pct, abs=0.005)


# --- The bond after a year --------------------------------------------------------------


def test_bond_after_one_year():
    times, amounts, coupon = returns.after_one_year(*UNEVEN)
    assert times == pytest.approx([0.4, 1.4, 2.4])
    assert amounts.tolist() == [60.0, 60.0, 1060.0]
    assert coupon == 60.0


def test_coupon_paid_exactly_after_a_year_is_received():
    times, amounts, coupon = returns.after_one_year(*whole_years(3))
    assert times.tolist() == [1.0, 2.0]
    assert amounts.tolist() == [50.0, 1050.0]
    assert coupon == 50.0


@pytest.mark.parametrize("maturity", [0.7, 1.0])
def test_bond_that_matures_within_a_year_is_rejected(maturity):
    with pytest.raises(ValueError, match="matures within a year"):
        returns.after_one_year([maturity], [1050.0])


# --- Single sources ----------------------------------------------------------------------


@pytest.mark.parametrize("flows", [UNEVEN, whole_years(3), whole_years(10)])
def test_coupon_and_pull_to_par_earn_the_yield_except_on_the_coupon(flows):
    # If the coupon were reinvested at the yield y, the return would be exactly y. It is not, so
    # the interest from the coupon date to the end of the year is missing.
    result = returns.one_year_result(*flows, RISING, STEEPENING)
    y, coupon = result["ytm_pct"] / 100, result["coupon"]
    missing = coupon * ((1 + y) ** (1 - flows[0][0]) - 1)
    earned = result["coupon"] + result["pull_to_par"]
    assert earned == pytest.approx(y * result["value"] - missing)


@pytest.mark.parametrize("shift, rate", [(STEEPENING, 0.05), (FLATTENING, 0.06)])
def test_shift_is_read_for_the_time_left_after_a_year(shift, rate):
    # The bond has 2 years left today and 1 year left when the curve moves. At 1 year the steeper
    # curve is unchanged and the flatter one is higher by 1 percentage point.
    result = returns.one_year_result(*whole_years(2), flat(0.05), shift)
    assert result["yield_change"] == pytest.approx(1050 / (1 + rate) - 1000, abs=1e-9)


# --- Table of results ---------------------------------------------------------------------


def check_against_plain_sums(table, portfolio, quotes, spot_curve, shifts):
    """Compare every row with prices written out again, starting from dates and not from times."""
    settlement = quotes["settlement_date"].iloc[0]
    year_later = settlement + pd.DateOffset(years=1)
    prices = pricing.price_table(quotes).set_index("series")["dirty_price"]
    bonds = portfolio.set_index("series")
    for row in table.itertuples():
        bond, today = bonds.loc[row.series], prices[row.series]
        coupon = 10 * bond.coupon_pct
        _, days = pricing.coupon_schedule(bond.maturity, year_later)
        after = 0.0
        for day in days:
            t = (day - year_later).days / 365
            cash = coupon + 1000 * (day == bond.maturity)
            rate = np.interp(t, *spot_curve) + np.interp(t, *shifts[row.scenario])
            after += cash / (1 + rate) ** t
        result = bond.quantity * (coupon + after - today)
        assert row.value == pytest.approx(bond.quantity * today, abs=1e-4)
        assert row.coupon == pytest.approx(bond.quantity * coupon)
        assert row.result == pytest.approx(result, abs=1e-4)
        four_sources = row.coupon + row.pull_to_par + row.roll_down + row.yield_change
        assert four_sources == pytest.approx(result, abs=1e-4)
        assert four_sources == pytest.approx(row.result, abs=1e-8)
        assert row.result_pct == pytest.approx(100 * result / (bond.quantity * today))


def test_four_sources_add_up_to_the_full_valuation():
    portfolio, quotes, spot_curve = sample_inputs()
    table = returns.return_table(portfolio, quotes, spot_curve, SHIFTS)
    assert table["scenario"].unique().tolist() == list(SHIFTS)
    assert table["series"].tolist() == portfolio["series"].tolist() * len(SHIFTS)
    check_against_plain_sums(table, portfolio, quotes, spot_curve, SHIFTS)
    # In the first scenario nothing happens to the curve, so three sources are left.
    assert (table.loc[table["scenario"] == "curve unchanged", "yield_change"] == 0).all()


def test_portfolio_totals_add_up():
    table = pd.DataFrame({
        "scenario": ["up", "up", "down", "down"], "value": [100.0, 300.0] * 2,
        "coupon": [5.0, 15.0] * 2, "pull_to_par": [1.0, -2.0] * 2, "roll_down": [0.5, 1.5] * 2,
        "yield_change": [-3.0, -26.0, 2.0, 24.0], "result": [3.5, -11.5, 8.5, 38.5],
    })
    totals = returns.portfolio_totals(table).set_index("scenario")
    assert totals.index.tolist() == ["up", "down"]
    assert totals.loc["up"].tolist() == [400, 20, -1, 2, -29, -8, -2]
    assert totals.loc["down"].tolist() == [400, 20, -1, 2, 26, 47, 11.75]


# --- Break-even -----------------------------------------------------------------------------


def test_reference_break_even():
    times, amounts = whole_years(3)
    modified = returns.duration_after_one_year(times, amounts, 0.06)
    full = returns.full_break_even([(1, times, amounts, ref.price(3, 0.06))])
    assert modified == pytest.approx(ref.MODIFIED_AFTER_1Y, abs=ref.MEASURE_TOL)
    assert returns.break_even(0.06, modified) == pytest.approx(ref.BREAK_EVEN, abs=1e-6)
    assert full == pytest.approx(ref.BREAK_EVEN_FULL, abs=1e-6)


def result_after_rise(holdings, rise):
    """Result of a portfolio in PLN when every yield to maturity rises by the same amount."""
    total = 0.0
    for quantity, times, amounts, dirty in holdings:
        y = pricing.ytm(dirty, times, amounts) + rise
        cash = amounts[times <= 1].sum()
        after = sum(a / (1 + y) ** (t - 1) for t, a in zip(times, amounts) if t > 1)
        total += quantity * (cash + after - dirty)
    return total


def test_result_is_zero_at_the_break_even():
    bond = (10, *UNEVEN, 1020.0)
    mixed = [bond, (3, *whole_years(10), ref.price(10, 0.065))]
    for holdings in ([bond], mixed):
        rise = returns.full_break_even(holdings)
        assert result_after_rise(holdings, rise) == pytest.approx(0, abs=1e-6)
        assert result_after_rise(holdings, rise - 0.001) > 0
        assert result_after_rise(holdings, rise + 0.001) < 0


def test_break_even_table():
    portfolio, quotes, _ = sample_inputs()
    quotes["settlement_date"] = pd.Timestamp("2026-11-24")  # leaves WS0428 with 1.4 years
    table = returns.break_even_table(portfolio, quotes).set_index("series")
    assert table.index.tolist() == [*portfolio["series"], "PORTFOLIO"]
    assert table.index[table["short_maturity"]].tolist() == ["WS0428"]

    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes)))
    holdings = [(bond.quantity, *payments[bond.series]) for bond in portfolio.itertuples()]
    for rise_pp, held in zip(table["full_break_even_pp"], [*([h] for h in holdings), holdings]):
        rise = rise_pp / 100
        assert result_after_rise(held, rise) == pytest.approx(0, abs=1e-6)

    # The formula for the portfolio: averages weighted by value, then one division.
    yields, durations, values = [], [], []
    for quantity, times, amounts, dirty in holdings:
        y = pricing.ytm(dirty, times, amounts)
        left = [(t - 1, a / (1 + y) ** (t - 1)) for t, a in zip(times, amounts) if t > 1]
        yields.append(100 * y)
        durations.append(sum(t * pv for t, pv in left) / sum(pv for _, pv in left) / (1 + y))
        values.append(quantity * dirty)
    exposure = sum(v * d for v, d in zip(values, durations))
    expected = [y / d for y, d in zip(yields, durations)]
    expected.append(sum(v * y for v, y in zip(values, yields)) / exposure)
    assert table["break_even_pp"].tolist() == pytest.approx(expected)

    # The average of single break-evens would be much too high.
    average = np.average(table["break_even_pp"].iloc[:-1], weights=values)
    assert average > 1.5 * table.loc["PORTFOLIO", "full_break_even_pp"]


def test_unquoted_bond_is_rejected():
    portfolio, quotes, spot_curve = sample_inputs()
    quotes = quotes[quotes["series"] != "WS0429"]
    with pytest.raises(ValueError, match="WS0429"):
        returns.return_table(portfolio, quotes, spot_curve, SHIFTS)
    with pytest.raises(ValueError, match="WS0429"):
        returns.break_even_table(portfolio, quotes)


# --- Shifts in small steps ------------------------------------------------------------------------


def test_grid_of_the_reference_bond():
    grid = returns.grid_table(*reference_inputs(), flat(0.06)).set_index("shift_pp")
    assert grid.index.tolist() == [quarter / 4 for quarter in range(-12, 13)]
    assert grid.loc[1, "result_pct"] == pytest.approx(100 * ref.RETURN_1Y_YIELD_TO_7, abs=1e-4)
    # Nothing moves and the curve is flat, so the bond earns its yield to maturity.
    assert grid.loc[0, "result_pct"] == pytest.approx(6)


def test_grid_agrees_with_the_scenarios():
    portfolio, quotes, spot_curve = sample_inputs()
    grid = returns.grid_table(portfolio, quotes, spot_curve).set_index("shift_pp")
    table = returns.return_table(portfolio, quotes, spot_curve, SHIFTS)
    totals = returns.portfolio_totals(table).set_index("scenario")
    names = {0: "curve unchanged"} | {pp: f"parallel {pp:+d} pp" for pp in (-2, -1, 1, 2)}
    for shift, name in names.items():
        assert grid.loc[shift].tolist() == pytest.approx(totals.loc[name].tolist())


def test_reference_shift_with_a_zero_result():
    # Without roll-down the curve can move by exactly the break-even.
    shift = returns.zero_result_shift(*reference_inputs(), flat(0.06))
    assert shift == pytest.approx(100 * ref.BREAK_EVEN_FULL, abs=1e-4)


def test_result_is_zero_at_this_shift():
    portfolio, quotes, spot_curve = sample_inputs()
    zero = returns.zero_result_shift(portfolio, quotes, spot_curve) / 100
    moves = {"below": zero - 0.001, "at": zero, "above": zero + 0.001}
    shifts = {name: parallel(shift) for name, shift in moves.items()}
    table = returns.return_table(portfolio, quotes, spot_curve, shifts)
    results = returns.portfolio_totals(table)["result"]
    assert results[1] == pytest.approx(0, abs=1e-6)
    assert results[0] > 0 > results[2]


def test_room_from_roll_down():
    # Roll-down takes the yield of the reference bond from 6% to 5.5%, so a rise by half a
    # percentage point takes it back: 9.10 / (973.27 x 1.84) = 0.51 pp.
    room = returns.roll_down_room(ref.RETURN_SOURCES[2], ref.PRICE_AT_6, ref.MODIFIED_AFTER_1Y)
    assert room == pytest.approx(0.0051, abs=0.00005)


def test_room_from_roll_down_explains_the_later_zero():
    portfolio, quotes, spot_curve = sample_inputs()
    grid = returns.grid_table(portfolio, quotes, spot_curve).set_index("shift_pp").loc[0]
    whole = returns.break_even_table(portfolio, quotes).set_index("series").loc["PORTFOLIO"]
    after = whole["modified_duration_after"]
    room = 100 * returns.roll_down_room(grid["roll_down"], grid["value"], after)
    zero = returns.zero_result_shift(portfolio, quotes, spot_curve)
    assert whole["full_break_even_pp"] + room == pytest.approx(zero, abs=0.02)


# --- Real data --------------------------------------------------------------------------------


def test_real_portfolio():
    quotes = data.load_quotes(local_file("quotes.csv"))
    portfolio = data.load_portfolio()
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    shifts = SHIFTS | {"March 2026": march_2026_shift()}
    table = returns.return_table(portfolio, quotes, spot_curve, shifts)
    check_against_plain_sums(table, portfolio, quotes, spot_curve, shifts)

    totals = returns.portfolio_totals(table).set_index("scenario")
    value = risk.risk_table(portfolio, quotes)["value"].sum()
    assert totals["value"].to_numpy() == pytest.approx(value, abs=ref.PRICE_TOL)
    # Only the last source depends on the scenario.
    assert (totals[SOURCES[:3]].round(6).nunique() == 1).all()
    assert totals.loc["curve unchanged", "yield_change"] == 0


def test_real_break_even():
    quotes = data.load_quotes(local_file("quotes.csv"))
    table = returns.break_even_table(data.load_portfolio(), quotes).set_index("series")
    assert table.index[table["short_maturity"]].tolist() == ["WS0428"]
    # The formula leaves out convexity and the missing interest on coupons. Both are small.
    formula, full = table["break_even_pp"], table["full_break_even_pp"]
    assert formula.to_numpy() == pytest.approx(full.to_numpy(), rel=0.05)
    # The longer the bond, the smaller the rise in its yield that takes the whole result away.
    assert full.drop("PORTFOLIO").is_monotonic_decreasing
