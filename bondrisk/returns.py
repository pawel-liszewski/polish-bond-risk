"""Where the result after one year comes from, and how far yields can rise before it falls to zero.

The result has four sources, always calculated in this order:

1. coupon: interest received during the year,
2. pull-to-par: the bond is one year shorter and its yield is the same as today,
3. roll-down: the shorter bond gets the yield that today's curve gives for its new maturity,
4. yield change: the curve itself moves.

Conventions, on top of those in ``pricing``, ``curve`` and ``scenarios``:

* one year is 365 days, so every payment is exactly 1 year closer than today,
* prices are dirty, both today and after a year,
* a coupon paid during the year is kept as cash and earns no interest,
* the curve moves at the end of the year, and the shift is read for the time left at that moment,
* the break-even is a rise in yields to maturity from today's level, without roll-down.

The last point means that the break-even cannot be compared directly with a parallel scenario. On
a rising curve roll-down adds to the result, so the curve can move a little further than the
break-even before the result falls to zero.

``after`` and ``split_result`` take a period of any length. This module uses them for one year and
``explain`` for the days between two fixings.

Run ``python -m bondrisk.returns`` to write ``output/returns.csv`` (the portfolio),
``output/returns_bonds.csv`` (single positions), ``output/break_even.csv`` and
``output/returns_grid.csv`` (parallel shifts in small steps, for the slider on the dashboard).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bondrisk import curve, data, pricing, risk, scenarios

UNCHANGED = {"curve unchanged": ([1, 10], [0.0, 0.0])}
BREAK_EVEN_LIMIT = 10.0  # a rise with a zero result is searched between 0 and 1000 pp
SHORT_MATURITY = 2.0  # years; below this the break-even is very large and says little

AMOUNTS = ["value", "coupon", "pull_to_par", "roll_down", "yield_change", "result"]


def after(times, amounts, years):
    """The same bond some time later: times and amounts still to come, and the cash received.

    t becomes t - h,  C = sum of CF_t for t <= h

    CF_t: payment in PLN, t: years to the payment, h: length of the period in years (``years``).
    A payment made exactly at the end of the period is already received, so it is part of C and
    not of the later price. A bond that matures within the period is rejected, because its result
    would depend on reinvesting the face value.
    """
    times, amounts = np.asarray(times), np.asarray(amounts)
    if times[-1] <= years:
        period = "a year" if years == 1 else f"{years:.2f} years"
        raise ValueError(f"the bond matures within {period} (after {times[-1]:.2f} years)")
    received = times <= years
    return times[~received] - years, amounts[~received], float(amounts[received].sum())


def after_one_year(times, amounts):
    """``after`` for a period of one year: t becomes t - 1."""
    return after(times, amounts, 1)


def split_result(times, amounts, spot_curve, shift, years):
    """Result of one bond over a period in PLN, split into the four sources.

    coupon       = C
    pull-to-par  = P(y_0) - P_0
    roll-down    = P(s) - P(y_0)
    yield change = P(s + ds) - P(s)
    result       = C + P_1 - P_0,  where P_1 = P(s + ds)

    C: coupons paid in the period, P_0: dirty price today, P(...): dirty price at the end of the
    period, when every payment is closer by its length in years (``years``), discounted with
    y_0: today's yield to maturity, s: today's spot rates for the shorter times, or s + ds: the
    same rates after the move of the curve. Between two neighbouring prices only one thing changes,
    so the difference shows the effect of that thing alone. ``result`` comes from the full
    valuation, not from adding the sources.

    The three yields show the same path: today, after rolling down the curve, after its move.
    """
    before = curve.curve_price(times, amounts, spot_curve)
    y = pricing.ytm(before, times, amounts)
    times_left, amounts_left, coupon = after(times, amounts, years)

    same_yield = pricing.dirty_price(times_left, amounts_left, y)
    same_curve = curve.curve_price(times_left, amounts_left, spot_curve)
    moved = scenarios.shifted_price(times_left, amounts_left, spot_curve, shift)
    return {
        "value": before,
        "coupon": coupon,
        "pull_to_par": same_yield - before,
        "roll_down": same_curve - same_yield,
        "yield_change": moved - same_curve,
        "result": coupon + moved - before,
        "ytm_pct": 100 * y,
        "ytm_rolled_pct": 100 * pricing.ytm(same_curve, times_left, amounts_left),
        "ytm_after_pct": 100 * pricing.ytm(moved, times_left, amounts_left),
    }


def one_year_result(times, amounts, spot_curve, shift):
    """``split_result`` for a period of one year, the horizon of this module."""
    return split_result(times, amounts, spot_curve, shift, 1)


def return_table(portfolio, quotes, spot_curve, shifts):
    """Results of ``one_year_result`` for whole positions: one row per scenario and series.

    Amounts are in PLN for all bonds held in the series. ``result_pct`` is the rate of return
    r = (C + P_1 - P_0) / P_0 in percent.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes), strict=True))
    rows = []
    for name, shift in shifts.items():
        for bond in portfolio.itertuples():
            times, amounts, _ = payments[bond.series]
            result = one_year_result(times, amounts, spot_curve, shift)
            result |= {column: bond.quantity * result[column] for column in AMOUNTS}
            rows.append({"scenario": name, "series": bond.series} | result)
    table = pd.DataFrame(rows)
    table.insert(8, "result_pct", 100 * table["result"] / table["value"])
    return table


def portfolio_totals(table):
    """Sum of all positions: one row per scenario, result also in percent of today's value."""
    totals = table.groupby("scenario", sort=False, as_index=False)[AMOUNTS].sum()
    totals["result_pct"] = 100 * totals["result"] / totals["value"]
    return totals


def duration_after_one_year(times, amounts, y):
    """Modified duration that the bond will have after a year if its yield does not change.

    D_mod = D_Mac / (1 + y),  with every t replaced by t - 1

    y: today's yield to maturity as a fraction. The price is checked at the end of the year, so
    this duration and not today's one says how much a rise in the yield will cost.
    """
    times_left, amounts_left, _ = after_one_year(times, amounts)
    return risk.modified_duration(risk.macaulay_duration(times_left, amounts_left, y), y)


def break_even(y, modified_after):
    """Break-even from the short formula: rise in the yield that brings the result to zero.

    result = YTM - D_mod * dy = 0,  so  dy = YTM / D_mod

    YTM: today's yield to maturity as a fraction, D_mod: modified duration after a year. The
    formula leaves out roll-down, convexity and the interest lost on a coupon that is paid during
    the year and not reinvested. For the portfolio both numbers are averages weighted by today's
    value of the positions.
    """
    return y / modified_after


def full_break_even(holdings):
    """Break-even from the full valuation: the same rise in all yields that gives a zero result.

    sum of q_i * (C_i + P_i(y_i + dy) - P_0,i) = 0,  solved for dy

    holdings: list of (quantity, times, amounts, dirty price), one item for a single bond.
    q_i: quantity, C_i: coupon received in the year, P_i: dirty price after a year, y_i: today's
    yield to maturity, P_0,i: dirty price today. A higher dy always lowers the result, so there is
    one solution and ``brentq`` finds it.
    """
    positions = []
    for quantity, times, amounts, dirty in holdings:
        y = pricing.ytm(dirty, times, amounts)
        positions.append((quantity, y, dirty, *after_one_year(times, amounts)))

    def result(dy):
        return sum(
            quantity * (coupon + pricing.dirty_price(times_left, amounts_left, y + dy) - dirty)
            for quantity, y, dirty, times_left, amounts_left, coupon in positions
        )

    return brentq(result, 0, BREAK_EVEN_LIMIT, xtol=1e-12)


def break_even_table(portfolio, quotes):
    """Break-even of every bond and of the portfolio, from the formula and the full valuation.

    Both are in percentage points. ``short_maturity`` marks bonds with less than 2 years left:
    after a year almost no duration remains, so their break-even is very large and says little.
    The break-even of the portfolio is not the average of the single ones. That average would be
    too high, because short bonds with a large break-even have little influence on the result.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes), strict=True))
    holdings, rows = [], []
    for bond in portfolio.itertuples():
        times, amounts, dirty = payments[bond.series]
        y = pricing.ytm(dirty, times, amounts)
        holdings.append((bond.quantity, times, amounts, dirty))
        rows.append({
            "series": bond.series,
            "years_to_maturity": times[-1],
            "ytm_pct": 100 * y,
            "modified_duration_after": duration_after_one_year(times, amounts, y),
            "full_break_even_pp": 100 * full_break_even(holdings[-1:]),
            "short_maturity": times[-1] < SHORT_MATURITY,
        })
    table = pd.DataFrame(rows)
    values = [quantity * dirty for quantity, _, _, dirty in holdings]
    total = {
        "series": "PORTFOLIO",
        "ytm_pct": np.average(table["ytm_pct"], weights=values),
        "modified_duration_after": np.average(table["modified_duration_after"], weights=values),
        "full_break_even_pp": 100 * full_break_even(holdings),
        "short_maturity": False,
    }
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    formula = break_even(table["ytm_pct"], table["modified_duration_after"])
    table.insert(4, "break_even_pp", formula)
    return table


def zero_result_shift(portfolio, quotes, spot_curve):
    """Parallel shift of the whole curve that brings the one-year result to zero, in pp.

    sum of q_i * (C_i + P_i(s + ds) - P_0,i) = 0,  solved for ds

    q_i: quantity, C_i: coupon received in the year, P_i: dirty price after a year from the spot
    rates s moved by ds, P_0,i: dirty price today. This is not the break-even: there every bond
    starts from its own yield today, and here it has already rolled down the curve.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes), strict=True))
    positions = []
    for bond in portfolio.itertuples():
        times, amounts, dirty = payments[bond.series]
        positions.append((bond.quantity, dirty, *after_one_year(times, amounts)))

    def result(ds):
        shift, total = ([1, 10], [ds, ds]), 0.0
        for quantity, dirty, times_left, amounts_left, coupon in positions:
            moved = scenarios.shifted_price(times_left, amounts_left, spot_curve, shift)
            total += quantity * (coupon + moved - dirty)
        return total

    return 100 * brentq(result, 0, BREAK_EVEN_LIMIT, xtol=1e-12)


def roll_down_room(roll_down, value, modified_after):
    """Rise in yields that takes back exactly what roll-down gave, as a fraction.

    R / V = D_mod * dy,  so  dy = R / (V * D_mod)

    R: roll-down for an unchanged curve in PLN, V: value of the portfolio today in PLN, D_mod:
    modified duration after a year. This is ``break_even`` with roll-down in place of the yield.
    It is most of the distance between the break-even and ``zero_result_shift``.
    """
    return break_even(roll_down / value, modified_after)


def grid_table(portfolio, quotes, spot_curve):
    """One-year result of the portfolio for all shifts of ``scenarios.GRID``, one row per shift."""
    positions = return_table(portfolio, quotes, spot_curve, scenarios.GRID)
    return portfolio_totals(positions).rename(columns={"scenario": "shift_pp"})


def report(portfolio, quotes, yields_pl):
    """All tables of this module, keyed by the name of the output file."""
    march_2026 = scenarios.historical_shift(yields_pl, *scenarios.MARCH_2026)
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    shifts = UNCHANGED | scenarios.SCENARIOS | {"March 2026": march_2026}
    positions = return_table(portfolio, quotes, spot_curve, shifts)
    return {
        "returns_bonds.csv": positions,
        "returns.csv": portfolio_totals(positions),
        "break_even.csv": break_even_table(portfolio, quotes),
        "returns_grid.csv": grid_table(portfolio, quotes, spot_curve),
    }


def main():
    """Split the one-year result, find the break-evens, print the tables and save them."""
    yields_pl = data.load_yields(data.DATA_DIR / "yields_pl.csv", data.PL_TENORS)
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in report(data.load_portfolio(), data.load_quotes(), yields_pl).items():
        table.round(6).to_csv(pricing.OUTPUT_DIR / name, index=False, lineterminator="\n")
        print(table.round(2).to_string(index=False, na_rep="-"), end="\n\n")


if __name__ == "__main__":
    main()
