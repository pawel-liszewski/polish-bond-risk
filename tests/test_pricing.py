"""Prices, accrued interest, current yield and yield to maturity."""

import numpy as np
import pandas as pd
import pytest

import test_reference as ref
from bondrisk import data, pricing
from test_data import FIXTURES, local_file


def whole_years(years, coupon=50.0):
    """Times and amounts of a bond with whole years to maturity, as in the reference values."""
    amounts = np.full(years, coupon)
    amounts[-1] += pricing.FACE
    return np.arange(1, years + 1), amounts


def reference_inputs():
    """A hundred reference bonds as a portfolio and as a quote.

    From 25.01.2025 to 25.01.2028 there is no 29 February, so the times are exactly 1, 2, 3.
    """
    terms = {"series": ["PS0128"], "coupon_pct": [5.0], "maturity": pd.to_datetime(["2028-01-25"])}
    quotes = pd.DataFrame(terms | {
        "quote_date": pd.to_datetime(["2025-01-23"]),
        "settlement_date": pd.to_datetime(["2025-01-25"]),
        "clean_price": [ref.price(3, 0.06) / 10], "fixing_yield_pct": [6.0],
    })
    return pd.DataFrame(terms | {"quantity": [100]}), quotes


# --- Reference values -------------------------------------------------------------


@pytest.mark.parametrize(
    "years, y, expected",
    [
        (3, 0.06, ref.PRICE_AT_6),
        (3, 0.07, ref.PRICE_AT_7),
        (3, 0.05, ref.PRICE_AT_5),
        (2, 0.07, ref.PRICE_2Y_AT_7),
        (10, 0.065, ref.PRICE_10Y_AT_6_5),
    ],
)
def test_reference_prices(years, y, expected):
    price = pricing.dirty_price(*whole_years(years), y)
    assert price == pytest.approx(expected, abs=ref.PRICE_TOL)


def test_reference_ytm():
    assert pricing.ytm(950.0, *whole_years(3)) == pytest.approx(ref.YTM_AT_950, abs=1e-6)


def test_reference_price_from_dates():
    # From 25.01.2025 to 25.01.2028 there is no 29 February, so the times are exactly 1, 2, 3.
    last_coupon, payment_dates = pricing.coupon_schedule("2028-01-25", "2025-01-25")
    times, amounts = pricing.cash_flows(50.0, payment_dates, "2025-01-25")
    assert times.tolist() == [1.0, 2.0, 3.0]
    assert amounts.tolist() == [50.0, 50.0, 1050.0]
    price = pricing.dirty_price(times, amounts, 0.06)
    assert price == pytest.approx(ref.PRICE_AT_6, abs=ref.PRICE_TOL)


# --- Accrued interest and current yield ---------------------------------------------


def test_accrued_interest_after_73_days():
    # 50 PLN * 73 / 365 = 10 PLN, so a clean price of 980 PLN means paying 990 PLN.
    accrued = pricing.accrued_interest(50.0, "2025-04-25", "2026-04-25", "2025-07-07")
    assert accrued == pytest.approx(10.0)
    assert pricing.clean_price(990.0, accrued) == pytest.approx(980.0)


def test_accrued_interest_in_a_leap_year():
    # The period 25.04.2027-25.04.2028 has 366 days, 183 of them have passed.
    accrued = pricing.accrued_interest(50.0, "2027-04-25", "2028-04-25", "2027-10-25")
    assert accrued == pytest.approx(25.0)


def test_current_yield():
    assert pricing.current_yield(50.0, 980.0) == pytest.approx(0.0510, abs=0.0001)


# --- Coupon dates --------------------------------------------------------------------


@pytest.mark.parametrize(
    "settlement, last_coupon, payments",
    [
        ("2027-04-24", "2026-04-25", 3),  # one day before the coupon
        ("2027-04-25", "2027-04-25", 2),  # coupon day: that coupon belongs to the seller
        ("2027-04-26", "2027-04-25", 2),
        ("2029-04-24", "2028-04-25", 1),  # one day before maturity
    ],
)
def test_coupon_schedule(settlement, last_coupon, payments):
    found, payment_dates = pricing.coupon_schedule("2029-04-25", settlement)
    assert found == pd.Timestamp(last_coupon)
    assert len(payment_dates) == payments
    assert payment_dates[-1] == pd.Timestamp("2029-04-25")


def test_matured_bond_is_rejected():
    with pytest.raises(ValueError, match="maturity"):
        pricing.coupon_schedule("2029-04-25", "2029-04-25")


def test_only_the_dirty_price_jumps_on_the_coupon_day():
    dirty, clean = [], []
    for settlement in ["2027-04-24", "2027-04-25"]:
        last_coupon, payment_dates = pricing.coupon_schedule("2029-04-25", settlement)
        times, amounts = pricing.cash_flows(60.0, payment_dates, settlement)
        accrued = pricing.accrued_interest(60.0, last_coupon, payment_dates[0], settlement)
        dirty.append(pricing.dirty_price(times, amounts, 0.05))
        clean.append(pricing.clean_price(dirty[-1], accrued))
    # One day of interest (about 0.16 PLN) separates the drop from the full 60 PLN coupon.
    assert dirty[1] - dirty[0] == pytest.approx(-60.0, abs=0.2)
    assert clean[1] - clean[0] == pytest.approx(0.0, abs=0.05)


# --- Price table ------------------------------------------------------------------------


def test_price_table_on_sample_quotes():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    table = pricing.price_table(quotes).set_index("series")
    bond = table.loc["WS0429"]
    # Settlement 7.01.2026, last coupon 25.04.2025: 257 of 365 days, 57.50 * 257 / 365 = 40.49.
    assert bond["accrued_interest"] == pytest.approx(40.49, abs=0.01)
    assert bond["dirty_price"] == pytest.approx(1040.0 + 40.49, abs=0.01)
    # Discounting with the solved yield, written out by hand, gives the market price back.
    y = bond["ytm_pct"] / 100
    days = [108, 473, 839, 1204]
    price = sum(57.5 / (1 + y) ** (d / 365) for d in days) + 1000 / (1 + y) ** (1204 / 365)
    assert price == pytest.approx(bond["dirty_price"], abs=1e-6)


def test_coupon_current_yield_and_ytm_are_in_the_right_order():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    table = pricing.price_table(quotes)
    for coupon, row in zip(quotes["coupon_pct"], table.itertuples()):
        order = [coupon, row.current_yield_pct, row.ytm_pct]
        assert order == sorted(order, reverse=row.clean_price > pricing.FACE)


def test_real_ytm_matches_the_fixing():
    quotes = data.load_quotes(local_file("quotes.csv"))
    table = pricing.price_table(quotes)
    difference_bp = 100 * (table["ytm_pct"] - table["fixing_yield_pct"]).abs()
    over_a_year = table["years_to_maturity"] > 1
    # The fixing publishes yields rounded to 0.01%, so 0.5 bp is the rounding itself.
    assert over_a_year.sum() == 16
    assert (difference_bp[over_a_year] <= 0.5).all()
    # In the last coupon period the fixing uses simple interest and we compound annually.
    assert (difference_bp[~over_a_year] <= 3.0).all()


# --- Payments and points for the drawings -------------------------------------------------


def test_payments_of_the_reference_bond():
    payments = pricing.payment_table(*reference_inputs())
    assert payments["date"].tolist() == ["2026-01-25", "2027-01-25", "2028-01-25"]
    assert payments["years"].tolist() == [1, 2, 3]
    assert payments["coupon"].tolist() == [5000, 5000, 5000]
    assert payments["principal"].tolist() == [0, 0, 100_000]
    # 50 / 1.06, 50 / 1.06^2 and 1050 / 1.06^3 for one bond. Together they are the price.
    assert payments["present_value"].tolist() == pytest.approx([4716.98, 4449.98, 88_160.03], abs=1)
    assert payments["present_value"].sum() == pytest.approx(100 * ref.PRICE_AT_6, abs=1)


def test_payments_add_up_to_the_value_and_to_what_the_bonds_pay():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    portfolio = data.load_portfolio().assign(quantity=[300, 50, 100, 20, 10, 200])
    payments = pricing.payment_table(portfolio, quotes).groupby("series")
    dirty = pricing.price_table(quotes).set_index("series")["dirty_price"]
    for bond in portfolio.itertuples():
        held = payments.get_group(bond.series)
        assert held["present_value"].sum() == pytest.approx(bond.quantity * dirty[bond.series])
        assert held["principal"].tolist()[-1] == held["principal"].sum() == 1000 * bond.quantity
        # One coupon a year from the first one after January 2026 to maturity.
        first = 2026 if (bond.maturity.month, bond.maturity.day) > (1, 7) else 2027
        count = bond.maturity.year - first + 1
        assert held["coupon"].sum() == pytest.approx(10 * bond.coupon_pct * count * bond.quantity)


def test_yearly_payments_by_hand():
    payments = pd.DataFrame({
        "date": ["2027-04-25", "2028-04-25", "2027-01-25", "2027-10-25"],
        "coupon": [50.0, 50.0, 7.0, 3.0], "principal": [0.0, 1000.0, 200.0, 0.0],
    })
    table = pricing.yearly_payments(payments)
    assert table["year"].tolist() == [2027, 2028]
    assert table["coupon"].tolist() == [60, 50]
    assert table["principal"].tolist() == [200, 1000]
    assert table["total"].tolist() == [260, 1050]


def test_price_paths_of_the_reference_bond():
    paths = pricing.price_paths(*reference_inputs()).groupby("line")
    by_yield = paths.get_group("by yield")
    assert len(by_yield) == 21
    assert by_yield["x"].iloc[[0, 10, -1]].tolist() == pytest.approx([2, 6, 10])
    prices = np.interp([5.2, 6, 6.8], by_yield["x"], by_yield["price"])
    expected = [ref.price(3, 0.052), ref.PRICE_AT_6, ref.price(3, 0.068)]
    assert prices.tolist() == pytest.approx(expected, abs=ref.PRICE_TOL)
    # Pull-to-par: 973.27 today, 981.67 after a year, 1050 / 1.06 after two, 1000 at the end.
    by_time = paths.get_group("by time")
    assert by_time["x"].tolist() == [0, 1, 2, 3]
    expected = [ref.PRICE_AT_6, ref.PRICE_AFTER_1Y_AT_6, 1050 / 1.06, 1000]
    assert by_time["price"].tolist() == pytest.approx(expected, abs=ref.PRICE_TOL)


def test_report_has_only_the_bonds_held():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    portfolio = data.load_portfolio().iloc[:4]
    tables = pricing.report(portfolio, quotes)
    for name in ("pricing.csv", "payments.csv", "price_paths.csv"):
        assert tables[name]["series"].unique().tolist() == portfolio["series"].tolist()
    with pytest.raises(ValueError, match="WS0429"):
        pricing.report(portfolio, quotes[quotes["series"] != "WS0429"])
