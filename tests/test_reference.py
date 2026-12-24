"""Reference values for the whole project.

Stage 0 checks that the reference numbers themselves are right, using plain textbook sums
written here and no project code. From stage 1 on, the functions in ``bondrisk`` are tested
against the same constants. If a test fails, look for the cause; do not change the constant.
"""

from statistics import NormalDist

import pytest

PRICE_TOL = 0.01  # PLN
MEASURE_TOL = 0.0001

FACE = 1000.0

# 3-year bond, 5% annual coupon, yield 6%, whole years to maturity
PRICE_AT_6 = 973.27
PRICE_AT_7 = 947.51
PRICE_AT_5 = 1000.00
MACAULAY = 2.8573
MODIFIED = 2.6956
CONVEXITY = 10.0045
DV01 = 0.2624
YTM_AT_950 = 0.069018
PRICE_AFTER_1Y_AT_6 = 981.67
PRICE_AFTER_1Y_AT_5_5 = 990.77
RETURN_1Y_YIELD_TO_7 = 0.041684

# Other bonds
PRICE_2Y_AT_7 = 963.84
PRICE_10Y_AT_6_5 = 892.17
MODIFIED_10Y_AT_6_5 = 7.4921

# Curve
FORWARD_1_2 = 0.060096
SPOT_2 = 0.050252
SPOT_5_WITH_GAP = 0.0557
SPOT_4_WITH_GAP = 0.0530

# Portfolio: 100 three-year bonds (yield 6%) and 100 ten-year bonds (yield 6.5%)
PORTFOLIO_DV01 = 93.08
PORTFOLIO_DURATION = 4.99

# One-year result: coupon, pull-to-par, roll-down, yield change
RETURN_SOURCES = (50.00, 8.40, 9.10, -18.08)
RETURN_TOTAL = 49.42
RETURN_CURVE_UNCHANGED = 67.50

# The last source estimated from duration and convexity, and what this estimate misses
YIELD_CHANGE_ESTIMATE = -18.0746
UNEXPLAINED = -0.0032

# Accrued interest and pull-to-par of the clean price in the 29 days after a coupon, with the yield
# unchanged: the 3-year bond above and a 5-year bond with a 6% coupon at a yield of 5%
DAYS_29 = (3.9726, 0.5437)
DAYS_29_ABOVE_PAR = (4.7671, -0.7150)

# Rise in the yield of the 3-year bond that brings its one-year result to zero, without roll-down:
# from the formula YTM / modified duration after a year, and from the full valuation
MODIFIED_AFTER_1Y = 1.8415
BREAK_EVEN = 0.032583
BREAK_EVEN_FULL = 0.033846

# Change in the price of the 3-year bond in percent when its yield moves away from 6%:
# exact, from duration alone, from duration and convexity
PRICE_CHANGES = {
    0.01: (-2.65, -2.70, -2.65),
    0.02: (-5.20, -5.39, -5.19),
    -0.01: (2.75, 2.70, 2.75),
}

# Rise in 10-year yields from 27 February to 31 March 2026 in basis points. Poland: DS1035 at the
# second fixing of Treasury BondSpot Poland. Germany: Deutsche Bundesbank.
MARCH_2026_POLAND = 94
MARCH_2026_GERMANY = 34
MARCH_2026_SPREAD = 60

# March 2026 stress on a 10-year 5% bond
MARCH_2026_BEFORE = 1005.42
MARCH_2026_AFTER = 934.86
MARCH_2026_CHANGE = -0.0702

# VaR and ES
SAMPLE_RESULTS = [-8, -5, -3, -1, 0, 1, 2, 2, 4, 6]
VAR_80 = 5
ES_80 = 6.5

# Quick formula for the portfolio above when monthly changes in yields have a standard deviation of
# 30 bp, at the 95% level, in PLN rounded to tens
NORMAL_VAR_95 = 4590
NORMAL_ES_95 = 5760
NORMAL_TOL = 5

# Correlation of stocks and bonds: changes in four weeks in percent, and the result to 0.01
CORRELATIONS = [
    ([-4, 2, 3, -1], [0.6, -0.4, 0.2, -0.4], -0.47),
    ([2, -2, 1, -1], [0.1, -0.5, 0.5, -0.1], 0.79),
]
CORRELATION_TOL = 0.005


def flows(years, coupon=50.0):
    return [(t, coupon + (FACE if t == years else 0.0)) for t in range(1, years + 1)]


def price(years, y):
    return sum(cash / (1 + y) ** t for t, cash in flows(years))


def modified(years, y):
    weighted = sum(t * cash / (1 + y) ** t for t, cash in flows(years))
    return weighted / price(years, y) / (1 + y)


def test_prices():
    assert price(3, 0.06) == pytest.approx(PRICE_AT_6, abs=PRICE_TOL)
    assert price(3, 0.07) == pytest.approx(PRICE_AT_7, abs=PRICE_TOL)
    assert price(3, 0.05) == pytest.approx(PRICE_AT_5, abs=PRICE_TOL)
    assert price(3, YTM_AT_950) == pytest.approx(950.0, abs=PRICE_TOL)
    assert price(2, 0.07) == pytest.approx(PRICE_2Y_AT_7, abs=PRICE_TOL)
    assert price(10, 0.065) == pytest.approx(PRICE_10Y_AT_6_5, abs=PRICE_TOL)


def test_risk_measures():
    base = price(3, 0.06)
    convexity = sum(t * (t + 1) * cash / 1.06 ** (t + 2) for t, cash in flows(3)) / base
    assert modified(3, 0.06) * 1.06 == pytest.approx(MACAULAY, abs=MEASURE_TOL)
    assert modified(3, 0.06) == pytest.approx(MODIFIED, abs=MEASURE_TOL)
    assert convexity == pytest.approx(CONVEXITY, abs=MEASURE_TOL)
    assert modified(3, 0.06) * base * 0.0001 == pytest.approx(DV01, abs=MEASURE_TOL)
    assert modified(10, 0.065) == pytest.approx(MODIFIED_10Y_AT_6_5, abs=MEASURE_TOL)


def test_portfolio():
    values = [100 * price(3, 0.06), 100 * price(10, 0.065)]
    durations = [modified(3, 0.06), modified(10, 0.065)]
    exposure = sum(v * d for v, d in zip(values, durations))
    assert exposure * 0.0001 == pytest.approx(PORTFOLIO_DV01, abs=0.01)
    assert exposure / sum(values) == pytest.approx(PORTFOLIO_DURATION, abs=0.01)


def test_curve():
    assert 1.05**2 / 1.04 - 1 == pytest.approx(FORWARD_1_2, abs=1e-6)
    assert 50 / 1.04 + 1050 / (1 + SPOT_2) ** 2 == pytest.approx(1000, abs=PRICE_TOL)
    spots = [0.04, 0.0451, 0.0503, SPOT_4_WITH_GAP, SPOT_5_WITH_GAP]
    assert SPOT_4_WITH_GAP == pytest.approx((spots[2] + spots[4]) / 2, abs=0.0001)
    value = sum(cash / (1 + spots[t - 1]) ** t for t, cash in flows(5, coupon=55.0))
    assert value == pytest.approx(1000, abs=0.5)  # spots are rounded to 0.01 pp


def test_one_year_result():
    start = price(3, 0.06)
    assert price(2, 0.06) == pytest.approx(PRICE_AFTER_1Y_AT_6, abs=PRICE_TOL)
    assert price(2, 0.055) == pytest.approx(PRICE_AFTER_1Y_AT_5_5, abs=PRICE_TOL)
    assert (price(2, 0.07) + 50) / start - 1 == pytest.approx(RETURN_1Y_YIELD_TO_7, abs=1e-6)
    sources = (
        50.0,
        price(2, 0.06) - start,
        price(2, 0.055) - price(2, 0.06),
        price(2, 0.065) - price(2, 0.055),
    )
    assert sources == pytest.approx(RETURN_SOURCES, abs=PRICE_TOL)
    assert sum(sources) == pytest.approx(RETURN_TOTAL, abs=PRICE_TOL)
    assert sum(sources[:3]) == pytest.approx(RETURN_CURVE_UNCHANGED, abs=PRICE_TOL)


def test_estimate_of_the_last_source():
    start, end = price(2, 0.055), price(2, 0.065)
    convexity = sum(t * (t + 1) * cash / 1.055 ** (t + 2) for t, cash in flows(2)) / start
    estimate = start * (-modified(2, 0.055) * 0.01 + 0.5 * convexity * 0.01**2)
    assert estimate == pytest.approx(YIELD_CHANGE_ESTIMATE, abs=MEASURE_TOL)
    assert end - start - estimate == pytest.approx(UNEXPLAINED, abs=MEASURE_TOL)


@pytest.mark.parametrize(
    "years, coupon, y, expected",
    [(3, 50.0, 0.06, DAYS_29), (5, 60.0, 0.05, DAYS_29_ABOVE_PAR)],
)
def test_29_days_with_an_unchanged_yield(years, coupon, y, expected):
    start, later = (
        sum(cash / (1 + y) ** (t - passed) for t, cash in flows(years, coupon))
        for passed in (0, 29 / 365)
    )
    accrued = coupon * 29 / 365
    assert (accrued, later - start - accrued) == pytest.approx(expected, abs=MEASURE_TOL)


def test_break_even():
    assert modified(2, 0.06) == pytest.approx(MODIFIED_AFTER_1Y, abs=MEASURE_TOL)
    assert 0.06 / modified(2, 0.06) == pytest.approx(BREAK_EVEN, abs=1e-6)
    # Zero result: 50 x + 1050 x^2 = price today - 50, where x = 1 / (1 + yield after a year).
    x = (-50 + (50**2 + 4 * 1050 * (price(3, 0.06) - 50)) ** 0.5) / (2 * 1050)
    assert 1 / x - 1 - 0.06 == pytest.approx(BREAK_EVEN_FULL, abs=1e-6)


def test_price_changes():
    base = price(3, 0.06)
    convexity = sum(t * (t + 1) * cash / 1.06 ** (t + 2) for t, cash in flows(3)) / base
    for dy, expected in PRICE_CHANGES.items():
        duration_part = -modified(3, 0.06) * dy
        results = (
            price(3, 0.06 + dy) / base - 1,
            duration_part,
            duration_part + 0.5 * convexity * dy**2,
        )
        assert [100 * change for change in results] == pytest.approx(expected, abs=0.005)


def test_march_2026():
    assert MARCH_2026_POLAND == MARCH_2026_GERMANY + MARCH_2026_SPREAD
    before, after = price(10, 0.0493), price(10, 0.0588)
    assert before == pytest.approx(MARCH_2026_BEFORE, abs=PRICE_TOL)
    assert after == pytest.approx(MARCH_2026_AFTER, abs=PRICE_TOL)
    assert after / before - 1 == pytest.approx(MARCH_2026_CHANGE, abs=MEASURE_TOL)


def test_var_and_es():
    k = round(len(SAMPLE_RESULTS) * 0.20)
    worst = sorted(SAMPLE_RESULTS)[:k]
    assert -worst[-1] == VAR_80
    assert -sum(worst) / k == ES_80


def test_var_and_es_from_the_normal_distribution():
    z = NormalDist().inv_cdf(0.95)
    var = z * PORTFOLIO_DV01 * 30
    es = NormalDist().pdf(z) / 0.05 * PORTFOLIO_DV01 * 30
    assert var == pytest.approx(NORMAL_VAR_95, abs=NORMAL_TOL)
    assert es == pytest.approx(NORMAL_ES_95, abs=NORMAL_TOL)


@pytest.mark.parametrize("stocks, bonds, expected", CORRELATIONS)
def test_correlation(stocks, bonds, expected):
    # All four averages are zero, so the changes are already deviations from the average.
    assert sum(stocks) == pytest.approx(0) == sum(bonds)
    covariance = sum(a * b for a, b in zip(stocks, bonds)) / 4
    sigma_stocks, sigma_bonds = (
        (sum(change**2 for change in changes) / 4) ** 0.5 for changes in (stocks, bonds)
    )
    rho = covariance / (sigma_stocks * sigma_bonds)
    assert rho == pytest.approx(expected, abs=CORRELATION_TOL)
