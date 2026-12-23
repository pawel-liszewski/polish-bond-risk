"""P&L explain: the actual result, its sources, both estimates, the limit and VaR."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import test_reference as ref
from bondrisk import curve, data, explain, pricing, returns, scenarios, var
from test_data import local_file
from test_pricing import whole_years
from test_returns import UNEVEN, curve_for_reference_bond, sources
from test_scenarios import RISING, STEEPENING, flat, parallel, sample_inputs
from test_var import invented_history

SOURCES = ["coupon", "pull_to_par", "roll_down", "yield_change"]
PERIOD = 29 / 365
START, END = pd.Timestamp("2026-01-07"), pd.Timestamp("2026-02-05")  # 29 days apart
INVENTED = [1.0, 3.0, 6.0, 12.0], [0.035, 0.045, 0.047, 0.056]
NO_CHANGE = parallel(0.0)


def fixing(quotes, spot_curve, settlement, digits=2):
    """The sample bonds priced on an invented curve for the given settlement day."""
    quotes = quotes.assign(
        quote_date=settlement - pd.Timedelta(days=2), settlement_date=settlement
    )
    flows = [bond[:2] for bond in curve.quoted_bonds(quotes)]
    dirty = np.array([curve.curve_price(*bond, spot_curve) for bond in flows])
    accrued = pricing.price_table(quotes)["accrued_interest"]
    return quotes.assign(clean_price=((dirty - accrued) / 10).round(digits))


def curves_of(*days):
    return [curve.bootstrap(curve.quoted_bonds(quotes)) for quotes in days]


def explain_sample(old, new):
    portfolio, *_ = sample_inputs()
    return explain.explain_table(portfolio, old, new, *curves_of(old, new)).set_index("series")


@pytest.fixture(scope="module")
def sample():
    """Portfolio, sample quotes, invented quotes 29 days later and the explained result."""
    portfolio, old, _ = sample_inputs()
    new = fixing(old, INVENTED, END)
    return portfolio, old, new, explain_sample(old, new)


# --- Reference values -------------------------------------------------------------


def test_reference_sources_and_estimate_after_one_year():
    result = 50 + ref.price(2, 0.065) - ref.price(3, 0.06)
    position = SimpleNamespace(quantity=1, accrued_change=0.0, result=result)
    spot_curve, change = curve_for_reference_bond(0.055), parallel(0.01)
    row = explain.explain_bond(position, *whole_years(3), spot_curve, change, change, 1)
    assert sources(row) == pytest.approx(ref.RETURN_SOURCES, abs=ref.PRICE_TOL)
    assert row["result"] == pytest.approx(ref.RETURN_TOTAL, abs=ref.PRICE_TOL)
    assert row["estimate"] == pytest.approx(ref.YIELD_CHANGE_ESTIMATE, abs=ref.MEASURE_TOL)
    assert row["unexplained"] == pytest.approx(ref.UNEXPLAINED, abs=ref.MEASURE_TOL)
    yields = [row[name] for name in ("ytm_pct", "ytm_rolled_pct", "ytm_after_pct")]
    assert yields == pytest.approx([6.0, 5.5, 6.5])
    # The curve is flat up to 2 years, so dy is the change in the yield to maturity.
    assert row["unexplained_from_dy"] == pytest.approx(0, abs=1e-6)
    assert row["unexplained_from_formula"] == pytest.approx(ref.UNEXPLAINED, abs=ref.MEASURE_TOL)


@pytest.mark.parametrize(
    "years, coupon, y, expected",
    [(3, 50.0, 0.06, ref.DAYS_29), (5, 60.0, 0.05, ref.DAYS_29_ABOVE_PAR)],
)
def test_reference_29_days_with_an_unchanged_curve(years, coupon, y, expected):
    flows = whole_years(years, coupon)
    # Without a payment the dirty price grows exactly at the yield to maturity.
    grown = pricing.dirty_price(*flows, y) * ((1 + y) ** PERIOD - 1)
    position = SimpleNamespace(quantity=1, accrued_change=coupon * PERIOD, result=grown)
    row = explain.explain_bond(position, *flows, flat(y), NO_CHANGE, NO_CHANGE, PERIOD)
    assert sources(row)[:2] == pytest.approx(expected, abs=ref.MEASURE_TOL)
    rest = ["roll_down", "yield_change", "estimate", "unexplained", "second_unexplained"]
    assert [row[name] for name in rest] == pytest.approx([0] * 5, abs=1e-9)


# --- A period of any length ----------------------------------------------------------


@pytest.mark.parametrize(
    "years, first, left, cash",
    [
        (0.1, 0.3, 4, 0.0),
        (0.4, 1.0, 3, 60.0),  # paid exactly at the end of the period
        (0.5, 0.9, 3, 60.0),
        (1.4, 1.0, 2, 120.0),
    ],
)
def test_bond_after_a_period(years, first, left, cash):
    times, amounts, received = returns.after(*UNEVEN, years)
    assert (times[0], len(times), received) == (pytest.approx(first), left, cash)
    assert amounts[-1] == 1060.0


def test_bond_that_matures_within_the_period_is_rejected():
    with pytest.raises(ValueError, match="matures within 0.50 years"):
        returns.after([0.3], [1050.0], 0.5)


def test_one_year_result_is_the_general_split_for_one_year():
    general = returns.split_result(*UNEVEN, RISING, STEEPENING, 1)
    assert general == returns.one_year_result(*UNEVEN, RISING, STEEPENING)


# --- Change in the curve ------------------------------------------------------------------


def test_curve_change_uses_the_same_maturity_on_both_curves():
    old, new = ([1.0, 3.0], [0.04, 0.06]), ([0.9, 2.9], [0.05, 0.07])
    # At 2 years: 5% on the old curve and 5% + 1.1 / 2 * 2 pp = 6.1% on the new one.
    maturities, changes = explain.curve_change(old, new, [2.0])
    assert maturities.tolist() == [2.0]
    assert changes.tolist() == pytest.approx([0.011])


def test_curve_change_rebuilds_the_new_curve(sample):
    _, old, new, _ = sample
    old_curve, new_curve = curves_of(old, new)
    change = explain.curve_change(old_curve, new_curve)
    times = np.linspace(0.01, new_curve[0][-1], 2000)
    rebuilt = curve.spot_rate(times, old_curve) + scenarios.shift_at(times, change)
    assert rebuilt == pytest.approx(curve.spot_rate(times, new_curve), abs=1e-12)


def test_last_common_maturity_is_the_end_of_the_shorter_curve():
    long, short = flat(0.05), ([1.0, 9.3], [0.05, 0.05])
    assert explain.last_common_maturity(long, short) == 9.3
    assert explain.last_common_maturity(short, long) == 9.3
    assert explain.curve_change(long, short)[0].tolist() == [1.0, 9.3]


def test_curve_that_does_not_move_gives_roll_down_only():
    # Both fixings are priced on the same rising line. Reading the old curve at the longer time
    # from the old day would show a fall in rates and count the roll-down twice.
    _, quotes, _ = sample_inputs()
    line = [1.0, 12.0], [0.03, 0.07]
    table = explain_sample(*(fixing(quotes, line, day, digits=10) for day in (START, END)))
    assert (table["roll_down"] > 0).all()
    assert (table["yield_change"].abs() < 0.05 * table["roll_down"]).all()


# --- Sources of the actual result -------------------------------------------------------------


def plain_dirty_price(bond, clean, day):
    """Dirty price from the clean price and dates, written out again without project code."""
    last = bond.maturity.replace(year=day.year)
    if last > day:
        last = last.replace(year=day.year - 1)
    period = (last.replace(year=last.year + 1) - last).days
    return 10 * clean + 10 * bond.coupon_pct * (day - last).days / period


def check_against_prices(portfolio, old, new, table):
    """The sources of every position add up to the result read from the prices of both days."""
    old_clean, new_clean = (day.set_index("series")["clean_price"] for day in (old, new))
    start, end = (day["settlement_date"].iloc[0] for day in (old, new))
    for bond in portfolio.itertuples():
        row = table.loc[bond.series]
        before = plain_dirty_price(bond, old_clean[bond.series], start)
        now = plain_dirty_price(bond, new_clean[bond.series], end)
        paid = 10 * bond.coupon_pct if start < bond.maturity.replace(year=end.year) <= end else 0
        expected = bond.quantity * (now + paid - before)
        assert row["value"] == pytest.approx(bond.quantity * before)
        assert row["result"] == pytest.approx(expected, abs=1e-6)
        assert row[SOURCES].sum() == pytest.approx(expected, abs=1e-6)
        parts = row[["unexplained_from_dy", "unexplained_from_formula"]].sum()
        assert row["unexplained"] == pytest.approx(parts, abs=1e-6)
        assert row["unexplained"] == pytest.approx(row["yield_change"] - row["estimate"], abs=1e-6)


def test_sources_add_up_to_the_result_from_prices(sample):
    *_, table = sample
    check_against_prices(*sample)
    # Only PS0130 pays a coupon in these 29 days: 100 bonds, 50 PLN each.
    assert table["cash_coupon"].tolist() == [0, 0, 5000, 0, 0, 0]


def test_coupon_paid_on_the_last_day_is_received():
    # PS0130 pays on 25 January, which is here the settlement day of the new fixing.
    portfolio, old, _ = sample_inputs()
    new = fixing(old, INVENTED, pd.Timestamp("2026-01-25"))
    table = explain_sample(old, new)
    check_against_prices(portfolio, old, new, table)
    assert table.loc["PS0130", "cash_coupon"] == 5000


def test_coupon_is_the_interest_for_29_days_also_when_it_is_paid(sample):
    portfolio, _, _, table = sample
    expected = portfolio["quantity"] * 10 * portfolio["coupon_pct"] * PERIOD
    assert table["coupon"].tolist() == pytest.approx(expected.tolist())


def test_yields_start_and_end_at_the_quoted_prices(sample):
    _, old, new, table = sample
    for name, quotes in (("ytm_pct", old), ("ytm_after_pct", new)):
        quoted = pricing.price_table(quotes).set_index("series")["ytm_pct"]
        assert table[name].tolist() == pytest.approx(quoted[table.index].tolist())


def test_bond_above_its_face_value_loses_on_pull_to_par(sample):
    *_, table = sample
    # Sample prices: 98 for WS0428, 104 for WS0429 and 105 for DS1033.
    assert table.loc["WS0428", "pull_to_par"] > 0
    assert (table.loc[["WS0429", "DS1033"], "pull_to_par"] < 0).all()


# --- Both estimates -----------------------------------------------------------------------------


def test_second_estimate_knows_only_four_maturities(sample):
    portfolio, old, new, table = sample
    old_curve, new_curve = curves_of(old, new)
    end = (pd.Timestamp("2036-04-25") - END).days / 365  # DS0436, the longest bond
    known = [1, 2, 5, end]
    moves = np.interp(known, *new_curve) - np.interp(known, *old_curve)
    for bond in portfolio.itertuples():
        left = (bond.maturity - END).days / 365
        own = np.interp(left, *new_curve) - np.interp(left, *old_curve)
        assert table.loc[bond.series, "dy_bp"] == pytest.approx(10_000 * own)
        between = np.interp(left, known, moves)
        assert table.loc[bond.series, "second_dy_bp"] == pytest.approx(10_000 * between)
    longest = table.loc["DS0436"]
    assert longest["second_estimate"] == pytest.approx(longest["estimate"])
    assert (table["second_estimate"] - table["estimate"]).abs().drop("DS0436").min() > 0.1


def test_price_change_of_a_single_bond():
    # Only DS1033 becomes dearer, by 1% of its face value: 10 bonds, 10 PLN each. Its yield falls
    # by 15.2 bp, but the rate at its maturity has to fall by 18.1 bp, because the rates for earlier
    # coupons stay the same. So the main estimate overshoots by 18.96 PLN (worked out by hand).
    # The second estimate knows no rate between 5 years and the last maturity and misses the change.
    _, quotes, _ = sample_inputs()
    old, new = (fixing(quotes, flat(0.05), day, digits=10) for day in (START, END))
    new.loc[new["series"] == "DS1033", "clean_price"] += 1
    row = explain_sample(old, new).loc["DS1033"]
    assert row["yield_change"] == pytest.approx(100)
    assert row["dy_bp"] == pytest.approx(-18.09, abs=0.01)
    assert row["estimate"] == pytest.approx(118.96, abs=0.01)
    assert row["unexplained"] == pytest.approx(-18.96, abs=0.01)
    assert row["unexplained_from_dy"] == pytest.approx(-18.96, abs=0.01)
    assert abs(row["second_estimate"]) < 5
    assert row["second_unexplained"] == pytest.approx(100, abs=5)


# --- The limit and VaR ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "yield_change, limit",
    [(-5000, 500), (5000, 500), (-3010, 301), (-3000, 300), (-1000, 300), (0, 300)],
)
def test_limit_is_the_larger_of_a_share_and_an_amount(yield_change, limit):
    assert explain.unexplained_limit(yield_change) == pytest.approx(limit)


def summary(**amounts):
    """Portfolio table for a yield change of -5000 PLN, so the limit is 500 PLN."""
    totals = dict.fromkeys(explain.AMOUNTS, 0.0) | {"yield_change": -5000.0, "result": -2000.0}
    against_var = {"var": 20_000.0, "verdict": "loss within VaR", "place": 300, "months": 1452}
    table = explain.portfolio_table(totals | amounts, against_var, 9.345)
    return table.set_index("item")


@pytest.mark.parametrize(
    "unexplained, size",
    [(0, "small"), (500, "small"), (-500, "small"), (500.01, "large"), (-500.01, "large")],
)
def test_unexplained_part_is_compared_with_the_limit(unexplained, size):
    table = summary(unexplained=unexplained)
    assert table.loc["limit", "amount"] == 500
    assert table.loc["unexplained", "note"].startswith(size)
    share = table.loc["unexplained / actual result", ["amount", "unit"]].tolist()
    assert share == [pytest.approx(100 * unexplained / -2000), "%"]


def test_second_estimate_is_for_information_only():
    table = summary(second_unexplained=4000.0)
    assert table.loc["unexplained", "note"].startswith("small")
    note = table.loc["second estimate", "note"]
    assert note == "rates for 1, 2, 5 and 9.35 years only: our curve has no 10-year rate"
    assert table.loc["unexplained by the second estimate", "note"] == "for information, no limit"
    others = table.drop(index="unexplained")["note"]
    assert not others.str.match("small|large").any()  # a verdict starts with one of these words


@pytest.mark.parametrize(
    "yield_change, verdict, place",
    [
        (-3, "loss within VaR", 3),
        (-5, "loss within VaR", 2),  # equal to VaR
        (-5.01, "loss larger than VaR", 2),
        (-9, "loss larger than VaR", 1),
        (0, "no loss, so this month does not test VaR", 5),
        (3, "no loss, so this month does not test VaR", 9),
    ],
)
def test_comparison_with_var(yield_change, verdict, place):
    result = explain.compare_with_var(yield_change, ref.SAMPLE_RESULTS, level=0.80)
    assert result == {"var": ref.VAR_80, "verdict": verdict, "place": place, "months": 10}


# --- The whole report -----------------------------------------------------------------------------


def test_report(sample):
    portfolio, old, new, table = sample
    yields = invented_history()  # ends after the old day
    tables = explain.report(portfolio, old, new, yields)
    bonds = tables["explain_bonds.csv"].set_index("series")
    assert bonds.index.tolist() == [*portfolio["series"], "PORTFOLIO"]
    totals = bonds.loc["PORTFOLIO", explain.AMOUNTS].astype(float)
    assert totals.tolist() == pytest.approx(table[explain.AMOUNTS].sum().tolist())

    amounts = tables["explain.csv"].set_index("item")["amount"]
    names = ["coupon", "pull-to-par", "roll-down", "yield change"]
    assert amounts[names].tolist() == pytest.approx(totals[SOURCES].tolist())
    assert amounts[names].sum() == pytest.approx(amounts["actual result"])
    estimate = amounts["estimate of the yield change"]
    assert amounts["unexplained"] == pytest.approx(amounts["yield change"] - estimate)
    parts = amounts[["unexplained, from the choice of dy", "unexplained, from the formula"]]
    assert amounts["unexplained"] == pytest.approx(parts.sum())
    missed = amounts["yield change"] - amounts["second estimate"]
    assert amounts["unexplained by the second estimate"] == pytest.approx(missed)

    # VaR is the monthly VaR 95% from the module ``var``, known on the old day.
    known = var.report(portfolio, old, yields)
    monthly = known["var.csv"].set_index(["version", "level_pct"]).loc[("main", 95)]
    assert amounts["monthly VaR 95% on the old day"] == pytest.approx(monthly["var"])
    worse = (known["var_results.csv"]["result"] < amounts["yield change"]).sum()
    assert amounts["place of the yield change"] == worse + 1


def test_wrong_quotes_are_rejected(sample):
    portfolio, old, new, _ = sample
    yields = invented_history()
    with pytest.raises(ValueError, match="must be later"):
        explain.report(portfolio, new, old, yields)
    for days in ((old, new[new["series"] != "WS0429"]), (old[old["series"] != "WS0429"], new)):
        with pytest.raises(ValueError, match="WS0429"):
            explain.report(portfolio, *days, yields)


# --- Real data --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    """Portfolio, both fixings, yields and the report; skipped where the real data are missing."""
    old = data.load_quotes(local_file("quotes.csv"))
    new = data.load_quotes(local_file("quotes_2026-12-21.csv"))
    yields = data.load_yields(local_file("yields_pl.csv"), data.PL_TENORS)
    portfolio = data.load_portfolio()
    return portfolio, old, new, yields, explain.report(portfolio, old, new, yields)


def test_real_sources_add_up_to_the_result_from_prices(real):
    portfolio, old, new, _, tables = real
    table = tables["explain_bonds.csv"].set_index("series").drop(index="PORTFOLIO")
    check_against_prices(portfolio, old, new, table)
    # No coupon is paid between 24 November and 23 December 2026, so with an unchanged yield the
    # value grows exactly at that yield for 29 days.
    assert (table["cash_coupon"] == 0).all()
    grown = table["value"] * ((1 + table["ytm_pct"] / 100) ** PERIOD - 1)
    earned = table["coupon"] + table["pull_to_par"]
    assert earned.tolist() == pytest.approx(grown.tolist(), abs=ref.PRICE_TOL)


def test_real_var_is_the_one_known_on_20_november(real):
    portfolio, old, _, yields, tables = real
    known = var.report(portfolio, old, yields)["var.csv"].set_index(["version", "level_pct"])
    rows = tables["explain.csv"].set_index("item")
    amount = rows.loc["monthly VaR 95% on the old day", "amount"]
    assert amount == pytest.approx(known.loc[("main", 95), "var"])
    assert "9.35 years" in rows.loc["second estimate", "note"]
