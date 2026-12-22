"""Duration, convexity and DV01 of single bonds and of the portfolio."""

import pytest

import test_reference as ref
from bondrisk import data, pricing, risk
from test_data import FIXTURES, local_file
from test_pricing import whole_years

# The project requires the formulas and the 1 bp revaluation to agree within 0.01. The method
# itself is far more precise than that, so the tests use a tighter limit.
BUMP_TOL = 0.001


def measures(times, amounts, y):
    """Macaulay duration, modified duration, convexity and DV01 from the formulas."""
    macaulay = risk.macaulay_duration(times, amounts, y)
    modified = risk.modified_duration(macaulay, y)
    price = pricing.dirty_price(times, amounts, y)
    return macaulay, modified, risk.convexity(times, amounts, y), risk.dv01(modified, price)


def positions(portfolio, quotes):
    """Quantity, times, amounts and yield of every position."""
    yields = pricing.price_table(quotes).set_index("series")["ytm_pct"] / 100
    settlement = quotes["settlement_date"].iloc[0]
    result = []
    for bond in portfolio.itertuples():
        _, payment_dates = pricing.coupon_schedule(bond.maturity, settlement)
        coupon = bond.coupon_pct / 100 * pricing.FACE
        times, amounts = pricing.cash_flows(coupon, payment_dates, settlement)
        result.append((bond.quantity, times, amounts, yields[bond.series]))
    return result


def portfolio_value(held, shift):
    """Value of the portfolio after moving every yield by the same amount."""
    return sum(n * pricing.dirty_price(times, amounts, y + shift) for n, times, amounts, y in held)


# --- Reference values -------------------------------------------------------------


def test_reference_measures():
    expected = (ref.MACAULAY, ref.MODIFIED, ref.CONVEXITY, ref.DV01)
    assert measures(*whole_years(3), 0.06) == pytest.approx(expected, abs=ref.MEASURE_TOL)


def test_reference_ten_year_bond():
    _, modified, _, _ = measures(*whole_years(10), 0.065)
    assert modified == pytest.approx(ref.MODIFIED_10Y_AT_6_5, abs=ref.MEASURE_TOL)


def test_reference_portfolio():
    values, modified, convexities = [], [], []
    for years, y in [(3, 0.06), (10, 0.065)]:
        flows = whole_years(years)
        values.append(100 * pricing.dirty_price(*flows, y))
        modified.append(measures(*flows, y)[1])
        convexities.append(measures(*flows, y)[2])
    total = risk.portfolio_risk(values, modified, convexities)
    assert total["position_dv01"] == pytest.approx(ref.PORTFOLIO_DV01, abs=0.01)
    assert total["modified_duration"] == pytest.approx(ref.PORTFOLIO_DURATION, abs=0.01)


# --- What changes duration -----------------------------------------------------------


@pytest.mark.parametrize(
    "years, coupon, y, expected",
    [
        (1, 50.0, 0.06, 0.94),  # maturity
        (5, 50.0, 0.06, 4.28),
        (10, 50.0, 0.06, 7.57),
        (5, 80.0, 0.06, 4.10),  # coupon
        (5, 50.0, 0.03, 4.44),  # yield
        (5, 50.0, 0.09, 4.13),
        (2, 40.0, 0.05, 1.87),
    ],
)
def test_modified_duration_of_other_bonds(years, coupon, y, expected):
    _, modified, _, _ = measures(*whole_years(years, coupon), y)
    assert modified == pytest.approx(expected, abs=0.005)


def test_single_payment():
    # One payment after 5 years: the average waiting time is 5 years, whatever the yield.
    # Convexity then has one term: 5 * 6 / 1.06^2.
    macaulay, modified, convexity, _ = measures([5.0], [1000.0], 0.06)
    assert macaulay == pytest.approx(5.0)
    assert modified == pytest.approx(5 / 1.06)
    assert convexity == pytest.approx(30 / 1.06**2)


# --- Independent check: prices after moving the yield by 1 bp -------------------------


@pytest.mark.parametrize("years, y", [(1, 0.06), (2, 0.07), (3, 0.06), (10, 0.065), (30, 0.03)])
def test_formulas_match_the_bump(years, y):
    flows = whole_years(years)
    assert measures(*flows, y)[1:] == pytest.approx(risk.bumped_measures(*flows, y), abs=BUMP_TOL)


def check_portfolio_against_revaluation(portfolio, quotes):
    """Compare every row and the portfolio totals with prices recalculated at +/- 1 bp."""
    table = risk.risk_table(portfolio, quotes)
    held = positions(portfolio, quotes)
    for row, (_, times, amounts, y) in zip(table.itertuples(), held, strict=True):
        formula = (row.modified_duration, row.convexity, row.dv01)
        assert formula == pytest.approx(risk.bumped_measures(times, amounts, y), abs=BUMP_TOL)

    total = risk.portfolio_risk(table["value"], table["modified_duration"], table["convexity"])
    base, up, down = (portfolio_value(held, shift) for shift in (0, 0.0001, -0.0001))
    assert total["value"] == pytest.approx(base, abs=ref.PRICE_TOL)
    slope = (down - up) / (2 * base * 0.0001)
    curvature = (up + down - 2 * base) / (base * 0.0001**2)
    assert total["modified_duration"] == pytest.approx(slope, abs=BUMP_TOL)
    assert total["convexity"] == pytest.approx(curvature, abs=BUMP_TOL)
    assert total["position_dv01"] == pytest.approx((down - up) / 2, abs=BUMP_TOL)
    return table


def test_sample_portfolio_matches_the_revaluation():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    portfolio = data.load_portfolio()
    # Different quantities, so that a mistake in the weights cannot cancel out.
    portfolio["quantity"] = [300, 50, 100, 20, 10, 200]
    check_portfolio_against_revaluation(portfolio, quotes)


def test_real_portfolio_matches_the_revaluation():
    quotes = data.load_quotes(local_file("quotes.csv"))
    table = check_portfolio_against_revaluation(data.load_portfolio(), quotes)
    # Coupons come back before maturity, so the average waiting time is shorter than the term.
    years = pricing.price_table(quotes).set_index("series")["years_to_maturity"]
    assert (table["macaulay_duration"].to_numpy() < years[table["series"]].to_numpy()).all()


# --- Risk table ------------------------------------------------------------------------


def test_risk_table_adds_up():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    portfolio = data.load_portfolio()
    portfolio["quantity"] = [300, 50, 100, 20, 10, 200]
    table = risk.risk_table(portfolio, quotes)
    prices = pricing.price_table(quotes).set_index("series")["dirty_price"][table["series"]]
    assert table["value"].to_numpy() == pytest.approx(prices.to_numpy() * portfolio["quantity"])
    assert table["position_dv01"].to_numpy() == pytest.approx(table["dv01"] * portfolio["quantity"])
    assert table[["value_share_pct", "dv01_share_pct"]].sum().tolist() == pytest.approx([100, 100])


def test_unquoted_bond_is_rejected():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    with pytest.raises(ValueError, match="WS0429"):
        risk.risk_table(data.load_portfolio(), quotes[quotes["series"] != "WS0429"])
