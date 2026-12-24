"""Dates and single numbers for the dashboard that have no table of their own.

Most of them are read from the finished tables of the other modules, so this module needs those
tables. That is why it has no command of its own: ``python -m bondrisk.dashboard`` calculates all
tables, writes them and adds ``output/summary.csv``.

A row has either a ``number`` or a ``date``, and a ``note`` that says what it is.
"""

import pandas as pd

from bondrisk import curve, equity, pricing, returns, var

MIN_YEARS = 1.0  # shorter bonds are not compared with the yields of the fixing


def fixing_difference(quotes):
    """How far our yields to maturity are from those published with the fixing.

    d = max of |y_i - y_i,fixing|

    y_i: our yield to maturity of bond i, y_i,fixing: the published one. Bonds with a year or less
    to maturity are left out: in the last coupon period the fixing uses simple interest, and we
    compound annually. Returns the number of compared bonds and d in basis points.
    """
    table = pricing.price_table(quotes)
    compared = table[table["years_to_maturity"] > MIN_YEARS]
    difference = 100 * (compared["ytm_pct"] - compared["fixing_yield_pct"]).abs()
    return len(compared), difference.max()


def without_strongest_year(weeks, by_period):
    """The correlation with WIG20 after leaving out the year in which it was the highest.

    weeks: ``equity.csv``, one row per week, by_period: ``equity_correlation.csv``. If one year
    makes most of the correlation, the number for the whole history says little about the others.
    Returns the year, the correlation of the remaining weeks and its ``equity.zero_band``.
    """
    years = by_period[by_period["period"].str.fullmatch(r"\d{4}")]
    strongest = years.loc[years["correlation"].idxmax(), "period"]
    rest = weeks[weeks["date"].str[:4] != strongest]
    rho = equity.correlation(rest["wig20_pct"], rest["portfolio_pct"])
    return int(strongest), rho, equity.zero_band(len(rest))


def worst_month(yields, results):
    """First and last day of the worst simulated month and its result in PLN.

    yields: the history of yields, results: ``var_results.csv``, where a month is dated with its
    last day. The first day is 21 trading days earlier, so the change in yields runs between them.
    """
    worst = results.loc[results["result"].idxmin()]
    days = yields["date"].dt.strftime("%Y-%m-%d").tolist()
    return days[days.index(worst["date"]) - var.MONTH], worst["date"], worst["result"]


def report(portfolio, quotes, new_quotes, yields, tables):
    """The table of this module, keyed by the name of the output file.

    new_quotes: the later fixing used by ``explain``, tables: tables of the other modules, keyed by
    the name of the file.
    """
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    nodes = tables["curve.csv"]
    before_longest = nodes["years_to_maturity"].shift()[
        nodes["series"] == portfolio.loc[portfolio["maturity"].idxmax(), "series"]
    ].iloc[0]
    bonds, fixing_bp = fixing_difference(quotes)
    compared = tables["curve_yearly.csv"].dropna(subset="difference_bp")
    reference_bp = compared["difference_bp"].abs()
    year, rho, band = without_strongest_year(
        tables["equity.csv"], tables["equity_correlation.csv"]
    )
    first_day, last_day, loss = worst_month(yields, tables["var_results.csv"])
    zero = returns.zero_result_shift(portfolio, quotes, spot_curve)

    def first(dates):
        return f"{dates.iloc[0]:%Y-%m-%d}"

    rows = [
        ("valuation day", None, first(quotes["quote_date"]), "all prices are from this fixing"),
        ("settlement day", None, first(quotes["settlement_date"]), "times are counted from it"),
        ("first day of the history", None, first(yields["date"]), "yields for VaR"),
        ("later fixing", None, first(new_quotes["quote_date"]), "end of the P&L explain"),
        ("bonds on the curve", len(nodes), None, "all fixed-coupon series of the fixing"),
        ("point before the longest bond", before_longest, None, "years, on our own curve"),
        ("bonds compared with the fixing", bonds, None, "more than a year to maturity"),
        ("largest difference from the fixing", fixing_bp, None, "bp, yield to maturity"),
        ("first year compared with the reference curve", compared["years"].min(), None, "years"),
        ("last year compared with the reference curve", compared["years"].max(), None, "years"),
        ("average difference from the reference curve", reference_bp.mean(), None, "bp, spot rate"),
        ("largest difference from the reference curve", reference_bp.max(), None, "bp, spot rate"),
        ("shift with a zero one-year result", zero, None, "pp, the whole curve"),
        ("year with the highest correlation", year, None, "portfolio and WIG20"),
        ("correlation without this year", rho, None, "all other weeks"),
        ("band without this year", band, None, "closer to zero than this could be chance"),
        ("worst month, first day", None, first_day, "yields change from this day"),
        ("worst month, last day", None, last_day, "to this day"),
        ("worst month, result", loss, None, "PLN, for the portfolio of today"),
    ]
    return {"summary.csv": pd.DataFrame(rows, columns=["item", "number", "date", "note"])}
