"""Bootstrapping, interpolation and forward rates."""

import json

import numpy as np
import pandas as pd
import pytest

import test_reference as ref
from bondrisk import curve, data, pricing
from test_data import FIXTURES, local_file
from test_pricing import whole_years

RATE_TOL = 1e-6
ROUNDED_TOL = 0.0001  # for reference rates given with two decimals in percent


def single_payment(years, rate):
    """A bond with one payment, which sets the spot rate for its maturity directly."""
    return [float(years)], [1000.0], 1000.0 / (1 + rate) ** years


def bond(years, coupon, price):
    return *whole_years(years, coupon), price


# --- Reference values -------------------------------------------------------------


def test_reference_bootstrap():
    _, rates = curve.bootstrap([single_payment(1, 0.04), bond(2, 50.0, 1000.0)])
    assert rates == pytest.approx([0.04, ref.SPOT_2], abs=RATE_TOL)


def test_reference_bootstrap_with_a_gap():
    # No bond matures after 4 years, so the coupon of that year needs an interpolated rate.
    known = [single_payment(t, s) for t, s in [(1, 0.04), (2, 0.0451), (3, 0.0503)]]
    result = curve.bootstrap([*known, bond(5, 55.0, 1000.0)])
    assert result[0].tolist() == [1, 2, 3, 5]
    assert result[1][-1] == pytest.approx(ref.SPOT_5_WITH_GAP, abs=ROUNDED_TOL)
    assert curve.spot_rate(4, result) == pytest.approx(ref.SPOT_4_WITH_GAP, abs=ROUNDED_TOL)
    # The five discounted payments, written out by hand, add up to the price.
    s1, s2, s3, s5 = result[1]
    value = 55 / (1 + s1) + 55 / (1 + s2) ** 2 + 55 / (1 + s3) ** 3
    value += 55 / (1 + (s3 + s5) / 2) ** 4 + 1055 / (1 + s5) ** 5
    assert value == pytest.approx(1000.0, abs=1e-6)


def test_reference_forward():
    assert curve.forward_rate(0.04, 1, 0.05, 2) == pytest.approx(ref.FORWARD_1_2, abs=RATE_TOL)


# --- Other small cases worked out by hand ------------------------------------------------


def test_two_year_bond_below_par():
    # 1003 - 50 / 1.045 = 955.15 is left for the last payment: (1 + s2)^2 = 1050 / 955.15.
    _, rates = curve.bootstrap([single_payment(1, 0.045), bond(2, 50.0, 1003.0)])
    assert rates[1] == pytest.approx((1050 / (1003 - 50 / 1.045)) ** 0.5 - 1, abs=RATE_TOL)
    assert rates[1] == pytest.approx(0.0485, abs=ROUNDED_TOL)


def test_forward_on_a_rising_and_an_inverted_curve():
    assert curve.forward_rate(0.045, 1, 0.048, 2) == pytest.approx(0.0510, abs=ROUNDED_TOL)
    assert curve.forward_rate(0.05, 1, 0.045, 2) == pytest.approx(0.0400, abs=ROUNDED_TOL)


def test_forward_over_part_of_a_year():
    # Growing at 4% for 1.5 years and at the forward rate for half a year equals 2 years at 5%.
    forward = curve.forward_rate(0.04, 1.5, 0.05, 2.0)
    assert 1.04**1.5 * (1 + forward) ** 0.5 == pytest.approx(1.05**2)


def test_interpolation_and_the_ends_of_the_curve():
    points = [3.0, 5.0], [0.051, 0.055]
    assert curve.spot_rate(4.5, points) == pytest.approx(0.054)
    assert curve.spot_rate([3.0, 5.0], points) == pytest.approx([0.051, 0.055])
    assert curve.spot_rate(0.5, points) == pytest.approx(0.051)  # flat before the first point
    with pytest.raises(ValueError, match="ends at 5.00"):
        curve.spot_rate([4.0, 5.1], points)


def test_two_bonds_with_the_same_maturity_are_rejected():
    with pytest.raises(ValueError, match="two bonds"):
        curve.bootstrap([bond(2, 50.0, 1000.0), bond(2, 40.0, 990.0)])


# --- Curves known in advance -----------------------------------------------------------


def sample_flows():
    """Payments of the sample bonds: real maturity dates, so the times are not whole years."""
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    return [(times, amounts) for times, amounts, _ in curve.quoted_bonds(quotes)]


def test_equal_yields_give_a_flat_curve():
    bonds = [(t, cash, pricing.dirty_price(t, cash, 0.05)) for t, cash in sample_flows()]
    result = curve.bootstrap(bonds)
    assert result[1] == pytest.approx(0.05, abs=1e-9)
    assert curve.yearly_table(result)["forward_pct"][1:].tolist() == pytest.approx([5.0] * 9)


def test_bootstrap_recovers_a_known_curve():
    flows = sample_flows()
    times = np.array(sorted(t[-1] for t, _ in flows))
    rates = 0.04 + 0.003 * times - 0.012 * np.sin(times)  # invented, both rising and falling
    prices = [
        sum(cash / (1 + np.interp(t, times, rates)) ** t for t, cash in zip(*flow))
        for flow in flows
    ]
    bonds = [(*flow, price) for flow, price in zip(flows, prices)]
    # The order of the bonds in the file must not matter.
    for shuffled in (bonds, bonds[::-1]):
        found_times, found_rates = curve.bootstrap(shuffled)
        assert found_times == pytest.approx(times)
        assert found_rates == pytest.approx(rates, abs=1e-9)


# --- Tables and real data -----------------------------------------------------------------


def check_curve_reproduces_prices(quotes):
    bonds = curve.quoted_bonds(quotes)
    result = curve.bootstrap(bonds)
    assert len(result[0]) == len(quotes)
    accrued = pricing.price_table(quotes)["accrued_interest"]
    for quoted, interest, (times, amounts, _) in zip(quotes["clean_price"], accrued, bonds):
        clean = curve.curve_price(times, amounts, result) - interest
        assert clean == pytest.approx(quoted / 100 * pricing.FACE, abs=ref.PRICE_TOL)
    return result


def test_sample_curve_reproduces_prices():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    result = check_curve_reproduces_prices(quotes)
    table = curve.node_table(quotes, result)
    assert table["years_to_maturity"].to_numpy() == pytest.approx(result[0])
    # One payment left: the spot rate is the yield to maturity.
    single = table[table["years_to_maturity"] < 1]
    assert single["spot_pct"].tolist() == pytest.approx(single["ytm_pct"].tolist())


def test_yearly_table_compares_from_two_years():
    points = [0.5, 9.4], [0.04, 0.05]
    reference = data.load_reference_curve("2026-01-05", FIXTURES / "yields_sample.json")
    table = curve.yearly_table(points, reference).set_index("years")
    assert table.index.tolist() == list(range(1, 10))
    assert table["difference_bp"].isna().tolist() == [True] + [False] * 8
    expected = 100 * (table.loc[5, "spot_pct"] - reference[5])
    assert table.loc[5, "difference_bp"] == pytest.approx(expected)


def test_todays_value_uses_the_rounded_rate():
    yearly = pd.DataFrame({"years": [1, 2], "spot_pct": [4.0042, 4.9958]})  # 4.00% and 5.00%
    table = curve.discounted_table(yearly)
    assert table["years"].tolist() == [1, 2]
    assert table["present_value"].tolist() == pytest.approx([1000 / 1.04, 1000 / 1.05**2])


def test_reference_curve_for_a_missing_day_is_rejected(tmp_path):
    path = tmp_path / "yields.json"
    path.write_text(json.dumps({"snaps": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no curve for 2026-01-05"):
        data.load_reference_curve("2026-01-05", path)


def test_real_curve_reproduces_prices():
    quotes = data.load_quotes(local_file("quotes.csv"))
    assert len(check_curve_reproduces_prices(quotes)[0]) == 18


def test_real_curve_is_close_to_yield_cartography():
    quotes = data.load_quotes(local_file("quotes.csv"))
    reference = data.load_reference_curve(quotes["quote_date"].iloc[0], local_file("yields.json"))
    table = curve.yearly_table(curve.bootstrap(curve.quoted_bonds(quotes)), reference)
    difference = table["difference_bp"].dropna().abs()
    assert len(difference) == 8
    # The limits were agreed before the first calculation, so they must stay as they are.
    assert (curve.AVERAGE_LIMIT_BP, curve.LARGEST_LIMIT_BP) == (5, 15)
    assert difference.mean() <= curve.AVERAGE_LIMIT_BP
    assert difference.max() <= curve.LARGEST_LIMIT_BP
