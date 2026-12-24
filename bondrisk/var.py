"""Value at Risk and Expected Shortfall of the portfolio, and a backtest of the daily VaR.

Both numbers come from a historical simulation: every change in yields that happened since 2021 is
put on today's curve and the whole portfolio is priced again. VaR and ES are read from the worst
end of these results. A quick formula based on DV01 checks the size of the numbers.

Conventions, on top of those in ``pricing``, ``risk``, ``curve`` and ``scenarios``:

* a result is a change in value in PLN, so a loss is negative; VaR and ES are positive losses,
* the move is instant: no time passes and no coupon is paid,
* only the changes in yields come from the past. The curve and the portfolio are always today's,
  also in the backtest, so it checks the method and not how this portfolio did in those years,
* a month is 21 trading days. Monthly windows overlap, so the history since 2021 has only about 70
  separate months. The 95% level rests on a few bad periods and the 99% level on even fewer.

The backtest covers the daily VaR from the last 250 days. It says nothing direct about the monthly
VaR, which uses the whole history.

Run ``python -m bondrisk.var`` to write ``output/var.csv`` (VaR and ES), ``output/var_check.csv``
(the quick formula), ``output/var_results.csv`` (all monthly results), ``output/var_periods.csv``
(the periods behind the worst of them), ``output/backtest.csv`` (every day of the backtest) and
``output/backtest_years.csv`` (exceedances by year).
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from bondrisk import curve, data, pricing, risk, scenarios

MONTH = 21  # trading days
LEVELS = (0.95, 0.99)
BACKTEST_LEVEL = 0.95
WINDOW = 250  # trading days before the one that is checked

# Days when the rate for some maturity moved by more than 20 bp and on the next day by more than
# 20 bp the other way. This may be noise in the source, so results are shown with and without them.
JUMP_DAYS = ("2022-06-20", "2022-08-03", "2022-10-12", "2023-01-09")

# This bond has 1.4 years left, and below 1.5 years the source fits single bonds worst. One version
# of the results reads its changes from the 2-year rate instead of a point between 1 and 2 years.
SHORT_BOND = "WS0428"


# --- From the history of yields to results ------------------------------------------


def yield_changes(yields, days):
    """Change in every spot rate over a number of trading days, one row per window.

    dy_k = y_k - y_(k - h)

    y_k: spot rate on day k, separately for 1, 2, 5 and 10 years, h: ``days``, 21 for a month and
    1 for a day. Rates are in percent in the history and fractions here. A row is dated with the
    last day of its window. The first h days have no change, so n days give n - h rows.
    """
    rates = yields.set_index("date") / 100
    return rates.diff(days).iloc[days:]


def simulate(portfolio, quotes, spot_curve, changes):
    """Result of every position after each past change in yields, from the full valuation.

    dV_k = V(y_0 + dy_k) - V(y_0)

    V: value of the position in PLN, y_0: today's spot rates, dy_k: one row of ``changes``. This is
    a scenario from ``scenarios`` repeated for every window. There is one row per window and one
    column per series; the sum of a row is the result of the portfolio. Between the maturities in
    ``changes`` the shift is a straight line, outside them the nearest one is used.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    payments = dict(zip(quotes["series"], curve.quoted_bonds(quotes), strict=True))
    tenors = data.tenor_years(changes.columns)
    results = {}
    for bond in portfolio.itertuples():
        times, amounts, _ = payments[bond.series]
        today = curve.curve_price(times, amounts, spot_curve)
        prices = np.array([
            scenarios.shifted_price(times, amounts, spot_curve, (tenors, change))
            for change in changes.to_numpy()
        ])
        results[bond.series] = bond.quantity * (prices - today)
    return pd.DataFrame(results, index=changes.index)


# --- VaR and ES ------------------------------------------------------------------------


def tail_count(count, level):
    """Number of worst results that VaR and ES are read from.

    k = n * (1 - alpha), rounded to a whole number, halves up

    n: number of results, alpha: confidence level. 1452 monthly windows give k = 73 at 95%, and
    250 days give k = 13. The rule is written out because ``round`` takes halves to the even
    number: round(250 * 0.05) is 12.
    """
    worst = math.floor(round(count * (1 - level), 6) + 0.5)
    if worst == 0:
        raise ValueError(f"{count} results are too few for the {level:.0%} level")
    return worst


def worst_results(results, level):
    """The k worst results in PLN, starting from the largest loss. See ``tail_count`` for k."""
    return np.sort(np.asarray(results))[:tail_count(len(results), level)]


def value_at_risk(results, level):
    """VaR: the loss that is not exceeded with the given probability.

    VaR = -q(1 - alpha) of dV

    dV: results in PLN, alpha: confidence level, q(1 - alpha): the value with 1 - alpha of the
    results below it, here the k-th worst result. The minus turns the loss into a positive number.
    VaR is only a threshold: it does not say how large the losses beyond it are.
    """
    return float(-worst_results(results, level)[-1])


def expected_shortfall(results, level):
    """ES: the average loss in the worst cases, the ones that VaR only counts.

    ES = -E[dV | dV <= -VaR]

    The average of the k worst results with the sign changed. It is never smaller than VaR, and it
    grows when the worst losses get worse, which VaR does not notice.
    """
    return float(-worst_results(results, level).mean())


def worst_periods(results, level, days):
    """The k worst results grouped into separate periods: a list with their places in ``results``.

    Windows of h trading days (``days``) share a day when they end less than h days apart, so one
    bad month gives many of the worst results. A new period starts when a window ends at least h
    days after the previous one of the worst. The results must be in the order of the days.
    """
    worst = tail_count(len(results), level)
    places = np.sort(np.argsort(np.asarray(results), kind="stable")[:worst])
    return np.split(places, np.flatnonzero(np.diff(places) >= days) + 1)


def separate_periods(results, level, days):
    """Number of separate periods behind the k worst results, see ``worst_periods``.

    Few periods mean that VaR and ES depend on a few events, however many windows there are.
    """
    return len(worst_periods(results, level, days))


def period_table(results, levels, days):
    """The periods of ``worst_periods`` with dates: one row per level and period.

    ``first_end`` and ``last_end`` are the last days of the first and the last window in the
    period, ``windows`` is the number of its windows among the k worst and ``largest_loss`` the
    worst result of the period in PLN, as a positive number.
    """
    rows = []
    for level in levels:
        for places in worst_periods(results, level, days):
            period = results.iloc[places]
            rows.append({
                "level_pct": 100 * level,
                "first_end": f"{period.index[0]:%Y-%m-%d}",
                "last_end": f"{period.index[-1]:%Y-%m-%d}",
                "windows": len(period),
                "largest_loss": -period.min(),
            })
    return pd.DataFrame(rows)


# --- The quick formula --------------------------------------------------------------------


def weighted_change(changes, maturities, dv01s):
    """One change in yields for the whole portfolio in basis points, for every window.

    dy = sum of w_i * dy(T_i),  w_i = DV01_i / DV01_port

    dy(T_i): change in the spot rate for the maturity T_i of bond i, DV01_i: DV01 of its position in
    PLN. Rates of different maturities move by different amounts. With these weights DV01_port * dy
    is the loss of all positions together, up to convexity. The standard deviation of the result is
    sigma in the formulas below.
    """
    weights = np.asarray(dv01s) / np.sum(dv01s)
    tenors = data.tenor_years(changes.columns)
    at_maturity = np.array([
        scenarios.shift_at(maturities, (tenors, change)) for change in changes.to_numpy()
    ])
    return pd.Series(at_maturity @ weights / risk.BASIS_POINT, index=changes.index)


def parametric_var(dv01, sigma, level):
    """Quick VaR from DV01 and the normal distribution.

    VaR = z * DV01_port * sigma

    DV01_port: loss of the portfolio in PLN when yields rise by 1 bp, sigma: standard deviation of
    the change in yields over the same horizon in bp, z: number of standard deviations, 1.645 for
    95% and 2.326 for 99%. The formula assumes that changes are normal with an average of zero and
    that all yields move together, and it leaves out convexity.
    """
    return float(norm.ppf(level) * dv01 * sigma)


def parametric_es(dv01, sigma, level):
    """Quick ES from DV01 and the normal distribution, with the assumptions of ``parametric_var``.

    ES = k * DV01_port * sigma,  k = phi(z) / (1 - alpha)

    phi(z): height of the normal curve at z, alpha: confidence level. k is the average distance of
    the results beyond z in standard deviations: 2.063 for 95% and 2.665 for 99%.
    """
    return float(norm.pdf(norm.ppf(level)) / (1 - level) * dv01 * sigma)


# --- Backtest ---------------------------------------------------------------------------------


def backtest(results, level=BACKTEST_LEVEL, window=WINDOW):
    """VaR for every day from earlier days only, compared with the result of that day.

    VaR_t is calculated from dV_(t - w), ..., dV_(t - 1).  Exceedance: dV_t < -VaR_t

    dV_t: result of day t in PLN, w: length of the window in days. Day t is not in its own window,
    because a model must not be tested on an answer it already knows. A loss equal to VaR is not an
    exceedance. The first w days only fill the window.
    """
    if len(results) <= window:
        raise ValueError(f"{len(results)} days are too few for a window of {window}")
    values = results.to_numpy()
    rows = []
    for day in range(window, len(values)):
        var = value_at_risk(values[day - window:day], level)
        rows.append({
            "date": results.index[day],
            "result": values[day],
            "var": var,
            "exceeded": bool(values[day] < -var),
        })
    return pd.DataFrame(rows)


def exceedance_table(tested, level=BACKTEST_LEVEL, window=WINDOW):
    """Days with a loss larger than VaR: in every year, in March 2026 and in total.

    share = exceedances / days,  expected = days * k / (w + 1)

    k: number of worst results in a window, w: length of the window. If all days came from the same
    distribution, a new day would be worse than the 13th worst of 250 with the probability
    13 / 251 = 5.18%. A correct total is not enough: when the exceedances come together, VaR reacts
    too slowly to larger moves. March 2026 has the same days as the stress test in ``scenarios``.
    """
    dates = tested["date"]
    start, end = pd.to_datetime(list(scenarios.MARCH_2026))
    periods = {str(year): dates.dt.year == year for year in dates.dt.year.unique()}
    periods["March 2026"] = (dates > start) & (dates <= end)
    periods["all days"] = dates.notna()
    table = pd.DataFrame([
        {
            "period": name,
            "days": int(chosen.sum()),
            "exceedances": int(tested.loc[chosen, "exceeded"].sum()),
        }
        for name, chosen in periods.items()
    ])
    table["expected"] = table["days"] * tail_count(window, level) / (window + 1)
    table["share_pct"] = 100 * table["exceedances"] / table["days"]
    return table


# --- Tables -------------------------------------------------------------------------------------


def var_table(versions, value):
    """VaR and ES in PLN and in percent of the portfolio: one row per version and level.

    versions: list of (name, horizon in trading days, levels, results in PLN), value: value of the
    portfolio today in PLN. ``worst`` is k, the number of results in the tail.
    """
    rows = []
    for name, days, levels, results in versions:
        for level in levels:
            var, es = value_at_risk(results, level), expected_shortfall(results, level)
            rows.append({
                "version": name,
                "horizon_days": days,
                "level_pct": 100 * level,
                "windows": len(results),
                "worst": tail_count(len(results), level),
                "separate_periods": separate_periods(results, level, days),
                "var": var,
                "es": es,
                "var_pct": 100 * var / value,
                "es_pct": 100 * es / value,
            })
    return pd.DataFrame(rows)


def check_table(versions, dv01):
    """The quick formula next to the simulation: one row per horizon and level.

    versions: list of (horizon in trading days, levels, results in PLN, weighted changes in bp),
    dv01: DV01 of the portfolio in PLN. A ratio is the simulated number divided by the one from the
    formula. It should be of the order of 1, not equal to 1: the formula leaves out the average
    change (``mean_bp``), convexity, and large moves that are more frequent than in a normal
    distribution.
    """
    rows = []
    for days, levels, results, weighted in versions:
        sigma = weighted.std()
        for level in levels:
            var, es = parametric_var(dv01, sigma, level), parametric_es(dv01, sigma, level)
            rows.append({
                "horizon_days": days,
                "level_pct": 100 * level,
                "dv01": dv01,
                "mean_bp": weighted.mean(),
                "sigma_bp": sigma,
                "formula_var": var,
                "formula_es": es,
                "var_ratio": value_at_risk(results, level) / var,
                "es_ratio": expected_shortfall(results, level) / es,
            })
    return pd.DataFrame(rows)


def report(portfolio, quotes, yields):
    """All tables of this module, keyed by the name of the output file.

    Only the history up to the valuation day is used, so newer data cannot change the result.
    """
    yields = data.history_until(yields, quotes["quote_date"].iloc[0])
    without_jumps = data.drop_days(yields, JUMP_DAYS)
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))

    def positions(history, days):
        return simulate(portfolio, quotes, spot_curve, yield_changes(history, days))

    monthly = positions(yields, MONTH)
    short_bond = portfolio[portfolio["series"] == SHORT_BOND]
    from_two_years = yield_changes(yields, MONTH).drop(columns="y1")
    two_year = simulate(short_bond, quotes, spot_curve, from_two_years)[SHORT_BOND]

    month = monthly.sum(axis=1)
    day = positions(yields, 1).sum(axis=1)
    versions = [
        ("main", MONTH, LEVELS, month),
        ("without jump days", MONTH, LEVELS, positions(without_jumps, MONTH).sum(axis=1)),
        (f"{SHORT_BOND} from the 2-year rate", MONTH, LEVELS,
         monthly.assign(**{SHORT_BOND: two_year}).sum(axis=1)),
        (f"daily, last {WINDOW} days", 1, (BACKTEST_LEVEL,), day.iloc[-WINDOW:]),
    ]

    held = risk.risk_table(portfolio, quotes)
    settlement = quotes["settlement_date"].iloc[0]
    maturities = (portfolio["maturity"] - settlement).dt.days / pricing.DAYS_PER_YEAR

    def weighted(days):
        return weighted_change(yield_changes(yields, days), maturities, held["position_dv01"])

    checks = [
        (MONTH, LEVELS, month, weighted(MONTH)),
        (1, (BACKTEST_LEVEL,), day.iloc[-WINDOW:], weighted(1).iloc[-WINDOW:]),
    ]

    tested = {
        "main": backtest(day),
        "without jump days": backtest(positions(without_jumps, 1).sum(axis=1)),
    }
    years = {name: exceedance_table(days) for name, days in tested.items()}
    results, days = month.rename("result").reset_index(), tested["main"]
    return {
        "var.csv": var_table(versions, held["value"].sum()),
        "var_check.csv": check_table(checks, held["position_dv01"].sum()),
        "var_results.csv": results.assign(date=results["date"].dt.strftime("%Y-%m-%d")),
        "var_periods.csv": period_table(month, LEVELS, MONTH),
        "backtest.csv": days.assign(date=days["date"].dt.strftime("%Y-%m-%d")),
        "backtest_years.csv": pd.concat(years, names=["version"]).reset_index(level="version"),
    }


def main():
    """Calculate all tables, save them to the output folder and print the short ones."""
    yields = data.load_yields(data.DATA_DIR / "yields_pl.csv", data.PL_TENORS)
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in report(data.load_portfolio(), data.load_quotes(), yields).items():
        table.round(6).to_csv(pricing.OUTPUT_DIR / name, index=False, lineterminator="\n")
        short = len(table) <= 20
        print(f"{name}: {len(table)} rows")
        print(table.round(2).to_string(index=False) if short else "(not printed)", end="\n\n")


if __name__ == "__main__":
    main()
