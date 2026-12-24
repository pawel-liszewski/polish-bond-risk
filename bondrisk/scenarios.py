"""What the portfolio gains or loses when the yield curve moves, and the spread to German Bunds.

A scenario is a shift of today's spot curve: a pair of lists with maturities in years and changes
in the spot rate as fractions (1 percentage point is 0.01). Every bond is priced again on the
shifted curve (full valuation), and the result is compared with the quick estimate from duration
and convexity.

Conventions, on top of those in ``pricing``, ``risk`` and ``curve``:

* the move is instant: no time passes and no coupon is paid,
* between the given maturities the shift is a straight line, outside them it does not change,
* in the estimate, dy is the change in the spot rate for the maturity of the bond.

The March 2026 scenario repeats the change in spot rates from 27 February to 31 March 2026 on
today's portfolio. It is not the result of this portfolio in March 2026: some of its bonds were
not quoted yet, and the others had longer maturities and lower yields.

Run ``python -m bondrisk.scenarios`` to write ``output/scenarios.csv`` (the portfolio),
``output/scenarios_bonds.csv`` (single positions), ``output/spread.csv`` (March 2026) and
``output/scenarios_grid.csv`` (parallel shifts in small steps, for the slider on the dashboard).
"""

import numpy as np
import pandas as pd

from bondrisk import curve, data, pricing, risk

SCENARIOS = {
    "parallel -2 pp": ([1, 10], [-0.02, -0.02]),
    "parallel -1 pp": ([1, 10], [-0.01, -0.01]),
    "parallel +1 pp": ([1, 10], [0.01, 0.01]),
    "parallel +2 pp": ([1, 10], [0.02, 0.02]),
    "bear steepening": ([1, 10], [0.0, 0.01]),  # long rates rise, the 1-year rate does not
    "bear flattening": ([1, 10], [0.01, 0.0]),  # short rates rise, the 10-year rate does not
}
# Parallel shifts from -3 to +3 pp every 0.25 pp, keyed by the shift in percentage points
GRID = {quarter / 4: ([1, 10], [quarter / 400] * 2) for quarter in range(-12, 13)}
MARCH_2026 = ("2026-02-27", "2026-03-31")
SPREAD_BOND = "DS1035"  # Polish 10-year bond in March 2026, 9.6 years to maturity

AMOUNTS = ["value", "change", "estimate", "error", "error_from_dy", "error_from_formula"]


def shift_at(t, shift):
    """Change in the spot rate for any maturity, read from the maturities given in a scenario.

    ds(t) = ds(t1) + (t - t1) / (t2 - t1) * (ds(t2) - ds(t1))

    t: maturity in years (a number or an array), t1 and t2: the nearest shorter and longer
    maturities in the scenario, ds: change in the spot rate as a fraction. Before the first
    maturity and after the last one the nearest change is used.
    """
    tenors, changes = shift
    return np.interp(t, tenors, changes)


def historical_shift(yields, start, end):
    """Change in spot rates between two days of the yield history, in the form of a scenario.

    ds_t = s_t(end) - s_t(start)

    s_t: spot rate for t = 1, 2, 5 and 10 years, in percent in the history, a fraction here.
    """
    rates = data.select_days(yields, [start, end])[data.PL_TENORS] / 100
    return data.tenor_years(data.PL_TENORS), (rates.iloc[1] - rates.iloc[0]).tolist()


def shifted_price(times, amounts, spot_curve, shift):
    """Dirty price of a bond after the curve has moved (full valuation).

    P = sum of CF_t / (1 + s_t + ds_t)^t

    CF_t: payment in PLN, t: years to the payment, s_t: today's spot rate for t years, ds_t: its
    change in the scenario, both as fractions. Every payment has its own rate and its own change,
    so early coupons react to short rates and the face value reacts to the long one.
    """
    times = np.asarray(times)
    rates = curve.spot_rate(times, spot_curve) + shift_at(times, shift)
    return pricing.dirty_price(times, amounts, rates)


def approximate_change(modified, convexity, dy):
    """Estimated relative change in price, without pricing the bond again.

    dP / P = -D_mod * dy + 1/2 * Conv * dy^2

    D_mod: modified duration, Conv: convexity, dy: change in yield as a fraction. The first term
    is a straight line. The second one adds the bend of the price curve and is positive whether
    the yield rises or falls.
    """
    return -modified * dy + 0.5 * convexity * dy**2


def bond_scenario(times, amounts, spot_curve, shift):
    """One bond in one scenario: full valuation, estimate and the two parts of its error, in PLN.

    error = estimate - full valuation = error from dy + error from the formula

    error from dy = estimate(dy) - estimate(dYTM)
    error from the formula = estimate(dYTM) - full valuation

    dy: change in the spot rate for the maturity of the bond, dYTM: actual change in its yield to
    maturity. The first part appears because coupons are discounted at other spot rates, which
    may move by a different amount. The second part is what duration and convexity miss even with
    the right change in yield. dYTM is known only after the full valuation, so the split explains
    the error but cannot be used to avoid the valuation.
    """
    before = curve.curve_price(times, amounts, spot_curve)
    after = shifted_price(times, amounts, spot_curve, shift)
    y = pricing.ytm(before, times, amounts)
    ytm_change = pricing.ytm(after, times, amounts) - y
    dy = shift_at(times[-1], shift)

    modified = risk.modified_duration(risk.macaulay_duration(times, amounts, y), y)
    convexity = risk.convexity(times, amounts, y)
    estimate = before * approximate_change(modified, convexity, dy)
    estimate_with_ytm = before * approximate_change(modified, convexity, ytm_change)
    change = after - before
    return {
        "value": before,
        "change": change,
        "estimate": estimate,
        "error": estimate - change,
        "error_from_dy": estimate - estimate_with_ytm,
        "error_from_formula": estimate_with_ytm - change,
        "dy_bp": dy / risk.BASIS_POINT,
        "ytm_change_bp": ytm_change / risk.BASIS_POINT,
    }


def scenario_table(portfolio, quotes, spot_curve, scenarios):
    """Results of ``bond_scenario`` for whole positions: one row per scenario and series.

    Amounts are in PLN for all bonds held in the series. ``change`` comes from the full
    valuation. A positive ``error`` means that the estimate was too optimistic.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes), strict=True))
    rows = []
    for name, shift in scenarios.items():
        for bond in portfolio.itertuples():
            times, amounts, _ = payments[bond.series]
            result = bond_scenario(times, amounts, spot_curve, shift)
            result |= {column: bond.quantity * result[column] for column in AMOUNTS}
            rows.append({"scenario": name, "series": bond.series} | result)
    table = pd.DataFrame(rows)
    table.insert(4, "change_pct", 100 * table["change"] / table["value"])
    return table


def portfolio_totals(table):
    """Sum of all positions: one row per scenario, change also in percent of the value."""
    totals = table.groupby("scenario", sort=False, as_index=False)[AMOUNTS].sum()
    totals.insert(3, "change_pct", 100 * totals["change"] / totals["value"])
    return totals


def grid_table(portfolio, quotes, spot_curve):
    """All shifts of ``GRID``: the full valuation next to the two parts of the estimate, in PLN.

    from duration  = -V * D_mod * dy
    from convexity = V * 1/2 * Conv * dy^2

    V: value of the position, D_mod: modified duration, Conv: convexity, dy: the shift as a
    fraction. ``change`` comes from the full valuation, so what is left after both parts is the
    error of the estimate. The first part changes its sign with the shift and the second one never
    does. One row per shift and series; PORTFOLIO is the sum of all positions.
    """
    positions = scenario_table(portfolio, quotes, spot_curve, GRID)
    held = risk.risk_table(portfolio, quotes).set_index("series").loc[positions["series"]]
    modified, convexity = held["modified_duration"].array, held["convexity"].array
    dy = positions["scenario"] / 100
    table = pd.DataFrame({
        "shift_pp": positions["scenario"],
        "series": positions["series"],
        "value": positions["value"],
        "change": positions["change"],
        "from_duration": positions["value"] * approximate_change(modified, 0, dy) + 0.0,
        "from_convexity": positions["value"] * approximate_change(0, convexity, dy),
    })
    whole = table.drop(columns="series").groupby("shift_pp", as_index=False).sum()
    table = pd.concat([table, whole.assign(series="PORTFOLIO")], ignore_index=True)
    table.insert(4, "change_pct", 100 * table["change"] / table["value"])
    return table.sort_values("shift_pp", kind="stable", ignore_index=True)


def split_move(polish, bund):
    """Split a change in the Polish 10-year yield into the Bund part and the spread part.

    spread = y_PL - y_DE,  so  dy_PL = dy_DE + change in the spread

    polish, bund: yields before and after the move in percent. Results are in basis points. The
    Bund part is shared by both countries, the rest is specific to Poland. The split is arithmetic
    and does not point to a cause. The spread is not credit risk alone: it also contains different
    central bank rates, currency risk, inflation and liquidity, and it widens when investors buy
    Bunds as a safe asset.
    """
    polish_before, polish_after = polish
    bund_before, bund_after = bund
    spread_before = 100 * (polish_before - bund_before)
    spread_after = 100 * (polish_after - bund_after)
    return {
        "spread_before_bp": spread_before,
        "spread_after_bp": spread_after,
        "polish_change_bp": 100 * (polish_after - polish_before),
        "bund_change_bp": 100 * (bund_after - bund_before),
        "spread_change_bp": spread_after - spread_before,
    }


def spread_table(yields_pl, yields_de, bond_yields):
    """The March 2026 move of the Polish 10-year yield, split for two measures of that yield.

    The main row uses ``bond_yields``, the yields of ``SPREAD_BOND`` on both days in percent. They
    are yields to maturity, like the Bund yield. The 10-year spot rate is only a check: on a
    rising curve it lies above the yield to maturity, so its spread is higher, but it should
    change by almost the same amount.
    """
    bund = data.select_days(yields_de, MARCH_2026)["y10"]
    spot = data.select_days(yields_pl, MARCH_2026)["y10"]
    return pd.DataFrame([
        {"polish_yield": f"{SPREAD_BOND} yield to maturity"} | split_move(bond_yields, bund),
        {"polish_yield": "10-year spot rate"} | split_move(spot, bund),
    ])


def report(portfolio, quotes, yields_pl, yields_de, bond_yields):
    """All tables of this module, keyed by the name of the output file.

    bond_yields: yields of ``SPREAD_BOND`` on both days of ``MARCH_2026`` in percent.
    """
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    scenarios = SCENARIOS | {"March 2026": historical_shift(yields_pl, *MARCH_2026)}
    positions = scenario_table(portfolio, quotes, spot_curve, scenarios)
    return {
        "scenarios_bonds.csv": positions,
        "scenarios.csv": portfolio_totals(positions),
        "spread.csv": spread_table(yields_pl, yields_de, bond_yields),
        "scenarios_grid.csv": grid_table(portfolio, quotes, spot_curve),
    }


def main():
    """Run all scenarios, split the March 2026 move, save the tables and print the short ones."""
    yields_pl = data.load_yields(data.DATA_DIR / "yields_pl.csv", data.PL_TENORS)
    yields_de = data.load_yields(data.DATA_DIR / "yields_de.csv", ["y10"])
    bond_yields = [data.load_bond_yield(SPREAD_BOND, day) for day in MARCH_2026]
    inputs = data.load_portfolio(), data.load_quotes(), yields_pl, yields_de, bond_yields
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in report(*inputs).items():
        table.round(6).to_csv(pricing.OUTPUT_DIR / name, index=False, lineterminator="\n")
        short = len(table) <= 50
        print(f"{name}: {len(table)} rows")
        print(table.round(2).to_string(index=False) if short else "(not printed)", end="\n\n")


if __name__ == "__main__":
    main()
