"""P&L explain: does the model explain what really happened to the portfolio between two fixings?

The actual result is read straight from the prices of both days. The model explains it with the
four sources from ``returns``: coupon, pull-to-par, roll-down and yield change. The first three
come from the full valuation. The yield change is estimated from duration and convexity, and what
this estimate misses is the unexplained part.

Conventions, on top of those in ``returns`` and ``scenarios``:

* the period runs from one settlement day to the other, because prices are for settlement,
* interest that builds up in the period belongs to the coupon, even when nothing has been paid
  yet, and pull-to-par is the change in the clean price. With this interest in pull-to-par, a bond
  above its face value would show a gain there, although its price falls towards the face value,
* the change in spot rates comes from our own curves of both days. They reproduce the prices of
  all bonds, so the four sources add up to the actual result,
* a positive unexplained part means that the portfolio earned more than the model says. The error
  in ``scenarios`` has the opposite sign,
* the limit for the unexplained part was set before the result was calculated.

The curves go through the price of every bond, so a price change of a single bond looks like a move
of the curve. The main estimate catches it, but overshoots: rates for the earlier coupons stay the
same, so the rate at maturity has to move by more than the yield. The second estimate is stricter.
It knows the change in rates only for 1, 2 and 5 years and for the last maturity that both curves
reach. Our own curve ends with the longest bond and has no 10-year rate, so the second estimate
resembles VaR, which uses 1, 2, 5 and 10 years, but is not the same. It is shown for information
and has no limit. For the longest bond both estimates are equal.

VaR describes losses from a change in yields alone. It is compared with the yield change and not
with the whole result. One period is an example of how the model works, not a proof.

Run ``python -m bondrisk.explain`` to write ``output/explain.csv`` (the portfolio and VaR) and
``output/explain_bonds.csv`` (single positions).
"""

import numpy as np
import pandas as pd

from bondrisk import curve, data, pricing, returns, scenarios, var

NEW_QUOTES = data.DATA_DIR / "quotes_2026-12-21.csv"
SECOND_YEARS = (1, 2, 5)  # maturities of the second estimate, next to the last common one
LIMIT_SHARE = 0.10  # of the yield change
LIMIT_PLN = 300.0  # 0.05% of the face value of the portfolio
VAR_LEVEL = 0.95

AMOUNTS = [
    "value", "cash_coupon", "coupon", "pull_to_par", "roll_down", "yield_change", "result",
    "estimate", "unexplained", "unexplained_from_dy", "unexplained_from_formula",
    "second_estimate", "second_unexplained",
]


# --- Change in the curve ----------------------------------------------------------------


def last_common_maturity(old_curve, new_curve):
    """The longest maturity in years that both curves reach. It stands in for 10 years.

    T_last = min(T_max of the old curve, T_max of the new curve)

    T_max: years to the maturity of the longest bond. For the fixings of 20 November and
    21 December 2026 this bond is DS0436. The old curve ends at 9.42 years and the new one at
    9.35 years, so T_last is 9.35 years.
    """
    return float(min(old_curve[0][-1], new_curve[0][-1]))


def curve_change(old_curve, new_curve, maturities=None):
    """Change in spot rates between two days, in the form of a shift from ``scenarios``.

    ds(T) = s_new(T) - s_old(T)

    T: years to the payment counted from the new day, the same on both curves. Every payment has
    also come closer since the old day, but roll-down already contains that. Reading the old curve
    at the longer time would count it twice.

    Without ``maturities`` T covers all points of both curves up to the last common maturity.
    Between them both curves are straight lines, so the old curve with this change is exactly the
    new one.
    """
    if maturities is None:
        points = np.union1d(old_curve[0], new_curve[0])
        maturities = points[points <= last_common_maturity(old_curve, new_curve)]
    maturities = np.asarray(maturities, dtype=float)
    changes = curve.spot_rate(maturities, new_curve) - curve.spot_rate(maturities, old_curve)
    return maturities, changes


# --- The actual result and its sources ------------------------------------------------------


def actual_results(portfolio, old_quotes, new_quotes):
    """Actual result of every position in PLN, straight from the prices of both days.

    result = q * (P_1 + K - P_0)

    q: quantity, P_0 and P_1: dirty prices on the old and the new day, K: coupons paid in between.
    No yield and no curve is used here, so the sources can be checked against this number.
    ``accrued_change`` is the interest that has built up: q * (AI_1 - AI_0).
    """
    old, new = (pricing.price_table(day).set_index("series") for day in (old_quotes, new_quotes))
    start, end = (day["settlement_date"].iloc[0] for day in (old_quotes, new_quotes))
    rows = []
    for bond in portfolio.itertuples():
        before, now = old.loc[bond.series], new.loc[bond.series]
        _, payment_dates = pricing.coupon_schedule(bond.maturity, start)
        paid = sum(day <= end for day in payment_dates) * bond.coupon_pct / 100 * pricing.FACE
        accrued_change = now["accrued_interest"] - before["accrued_interest"]
        rows.append({
            "series": bond.series,
            "quantity": bond.quantity,
            "value": bond.quantity * before["dirty_price"],
            "cash_coupon": bond.quantity * paid,
            "accrued_change": bond.quantity * accrued_change,
            "result": bond.quantity * (now["dirty_price"] + paid - before["dirty_price"]),
        })
    return pd.DataFrame(rows)


def explain_bond(position, times, amounts, old_curve, change, second_change, years):
    """Sources, both estimates and the unexplained part of one position in PLN.

    coupon       = K + AI_1 - AI_0
    pull-to-par  = (P(y_0) - AI_1) - (P_0 - AI_0)
    roll-down    = P(s_old) - P(y_0)
    yield change = P(s_new) - P(s_old)
    estimate     = P(s_old) * (-D_mod * dy + 1/2 * Conv * dy^2)
    unexplained  = result - (coupon + pull-to-par + roll-down + estimate)

    K: coupons paid in the period, AI_0 and AI_1: accrued interest on the old and the new day,
    P_0: dirty price on the old day, P(...): dirty price on the new day from the old yield to
    maturity y_0, the old curve s_old or the new curve s_new, dy: change in the spot rate for the
    maturity of the bond, D_mod and Conv: modified duration and convexity at P(s_old), where the
    move of the curve starts. Everything is multiplied by the quantity.

    position: one row of ``actual_results``, which also gives the result. change and
    second_change: ``curve_change`` for all maturities and for the few of the second estimate.
    years: length of the period. The unexplained part has two components, as in
    ``scenarios.bond_scenario``: the choice of dy and the formula itself.
    """
    split = returns.split_result(times, amounts, old_curve, change, years)
    times_left, amounts_left, _ = returns.after(times, amounts, years)
    first = scenarios.bond_scenario(times_left, amounts_left, old_curve, change)
    second = scenarios.bond_scenario(times_left, amounts_left, old_curve, second_change)

    quantity = position.quantity
    coupon = quantity * split["coupon"] + position.accrued_change
    pull_to_par = quantity * split["pull_to_par"] - position.accrued_change
    roll_down = quantity * split["roll_down"]
    left_to_explain = position.result - (coupon + pull_to_par + roll_down)
    return {
        "coupon": coupon,
        "pull_to_par": pull_to_par,
        "roll_down": roll_down,
        "yield_change": quantity * split["yield_change"],
        "result": position.result,
        "estimate": quantity * first["estimate"],
        "unexplained": left_to_explain - quantity * first["estimate"],
        "unexplained_from_dy": -quantity * first["error_from_dy"],
        "unexplained_from_formula": -quantity * first["error_from_formula"],
        "second_estimate": quantity * second["estimate"],
        "second_unexplained": left_to_explain - quantity * second["estimate"],
        "dy_bp": first["dy_bp"],
        "second_dy_bp": second["dy_bp"],
        "ytm_pct": split["ytm_pct"],
        "ytm_rolled_pct": split["ytm_rolled_pct"],
        "ytm_after_pct": split["ytm_after_pct"],
    }


def explain_table(portfolio, old_quotes, new_quotes, old_curve, new_curve):
    """Results of ``explain_bond`` for the whole portfolio: one row per series."""
    start, end = (day["settlement_date"].iloc[0] for day in (old_quotes, new_quotes))
    if end <= start:
        raise ValueError(f"the new fixing ({end:%Y-%m-%d}) must be later than the old one")
    years = (end - start).days / pricing.DAYS_PER_YEAR
    change = curve_change(old_curve, new_curve)
    few = (*SECOND_YEARS, last_common_maturity(old_curve, new_curve))
    second_change = curve_change(old_curve, new_curve, few)

    payments = dict(zip(old_quotes["series"], curve.quoted_bonds(old_quotes), strict=True))
    rows = []
    for position in actual_results(portfolio, old_quotes, new_quotes).itertuples():
        times, amounts, _ = payments[position.series]
        known = {name: getattr(position, name) for name in ("series", "value", "cash_coupon")}
        rows.append(known | explain_bond(
            position, times, amounts, old_curve, change, second_change, years
        ))
    return pd.DataFrame(rows)


# --- The limit and VaR ---------------------------------------------------------------------------


def unexplained_limit(yield_change):
    """The largest unexplained part of the portfolio that still counts as small, in PLN.

    limit = max(10% * |yield change|, 300 PLN)

    Only the yield change is estimated, so the unexplained part is measured against this source.
    The actual result would be a poor measure: time and a rise in yields can cancel out, and then
    even a tiny unexplained part is a large share of it. The fixed amount matters when the curve
    has hardly moved.
    """
    return max(LIMIT_SHARE * abs(yield_change), LIMIT_PLN)


def compare_with_var(yield_change, monthly_results, level=VAR_LEVEL):
    """The loss from the change in yields next to the monthly VaR known on the old day.

    loss = -(yield change),  compared with VaR

    monthly_results: simulated monthly results in PLN, from which VaR is read. A gain, or no
    change, says nothing about VaR, which describes losses. A loss equal to VaR is still within
    it, as in the backtest. ``place`` is the position of the yield change among the simulated
    months: 1 would be worse than all of them.
    """
    limit, loss = var.value_at_risk(monthly_results, level), -yield_change
    if loss <= 0:
        verdict = "no loss, so this month does not test VaR"
    elif loss <= limit:
        verdict = "loss within VaR"
    else:
        verdict = "loss larger than VaR"
    worse = int(np.sum(np.asarray(monthly_results) < yield_change))
    return {"var": limit, "verdict": verdict, "place": worse + 1, "months": len(monthly_results)}


# --- Tables --------------------------------------------------------------------------------------


def portfolio_table(totals, against_var, last_maturity):
    """The whole portfolio, one row per item: sources, estimates, unexplained part and VaR.

    totals: sums of ``AMOUNTS`` over all positions in PLN, against_var: ``compare_with_var``,
    last_maturity: ``last_common_maturity``. Only the main estimate is compared with the limit.
    """
    limit = unexplained_limit(totals["yield_change"])
    size = "small" if abs(totals["unexplained"]) <= limit else "large"
    few = f"{', '.join(map(str, SECOND_YEARS))} and {last_maturity:.2f} years"
    share = 100 * totals["unexplained"] / totals["result"]
    rule = f"{LIMIT_SHARE:.0%} of the yield change or {LIMIT_PLN:.0f} PLN, the larger one"
    return pd.DataFrame([
        ("coupon", totals["coupon"], "PLN", f"paid in cash: {totals['cash_coupon']:.2f}"),
        ("pull-to-par", totals["pull_to_par"], "PLN", "clean price, yield unchanged"),
        ("roll-down", totals["roll_down"], "PLN", "old curve, shorter maturity"),
        ("yield change", totals["yield_change"], "PLN", "full valuation"),
        ("actual result", totals["result"], "PLN", "from the prices of both days"),
        ("estimate of the yield change", totals["estimate"], "PLN", "duration and convexity"),
        ("unexplained", totals["unexplained"], "PLN", f"{size}, compared with the limit"),
        ("limit", limit, "PLN", rule),
        ("unexplained, from the choice of dy", totals["unexplained_from_dy"], "PLN", ""),
        ("unexplained, from the formula", totals["unexplained_from_formula"], "PLN", ""),
        ("unexplained / actual result", share, "%", "says little when the result is close to zero"),
        ("second estimate", totals["second_estimate"], "PLN",
         f"rates for {few} only: our curve has no 10-year rate"),
        ("unexplained by the second estimate", totals["second_unexplained"], "PLN",
         "for information, no limit"),
        (f"monthly VaR {VAR_LEVEL:.0%} on the old day", against_var["var"], "PLN",
         against_var["verdict"]),
        ("place of the yield change", against_var["place"], f"of {against_var['months']}",
         "among the simulated months, from the worst"),
    ], columns=["item", "amount", "unit", "note"])


def report(portfolio, old_quotes, new_quotes, yields):
    """Both tables of this module, keyed by the name of the output file.

    VaR uses only the history up to the old day, so it is the number known before the period.
    """
    for quotes in (old_quotes, new_quotes):
        data.check_portfolio_is_quoted(portfolio, quotes)
    old_curve, new_curve = (
        curve.bootstrap(curve.quoted_bonds(quotes)) for quotes in (old_quotes, new_quotes)
    )
    table = explain_table(portfolio, old_quotes, new_quotes, old_curve, new_curve)
    totals = table[AMOUNTS].sum()

    history = data.history_until(yields, old_quotes["quote_date"].iloc[0])
    changes = var.yield_changes(history, var.MONTH)
    monthly = var.simulate(portfolio, old_quotes, old_curve, changes).sum(axis=1)
    against_var = compare_with_var(totals["yield_change"], monthly)
    last_maturity = last_common_maturity(old_curve, new_curve)
    whole = pd.DataFrame([{"series": "PORTFOLIO"} | totals.to_dict()])
    return {
        "explain.csv": portfolio_table(totals, against_var, last_maturity),
        "explain_bonds.csv": pd.concat([table, whole], ignore_index=True),
    }


def main():
    """Explain the result between the two fixings, print both tables and save them."""
    yields = data.load_yields(data.DATA_DIR / "yields_pl.csv", data.PL_TENORS)
    quotes = data.load_quotes(), data.load_quotes(NEW_QUOTES)
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in report(data.load_portfolio(), *quotes, yields).items():
        table.round(6).to_csv(pricing.OUTPUT_DIR / name, index=False, lineterminator="\n")
        print(table.round(2).to_string(index=False, na_rep="-"), end="\n\n")


if __name__ == "__main__":
    main()
