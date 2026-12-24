"""Does the bond portfolio usually protect when the WIG20 stock index falls?

Weekly changes in WIG20 are put next to weekly results of the portfolio since 2021. The answer comes
from the ten worst weeks of the index: how often the portfolio gained in them and how much. The
correlation covers all weeks and shows if the relation is stable over time.

Conventions, on top of those in ``var``:

* a week runs from Monday to Sunday and ends on its last day with both a WIG20 close and a yield
  curve. It belongs to the year in which it ends,
* the result of the portfolio is the full valuation of today's portfolio after the weekly change in
  yields, in percent of its value today. No time passes and no coupon is paid,
* WIG20 is a price index, so its changes leave out dividends,
* a gain is a result above zero,
* the correlation uses results of the portfolio, not changes in yields. Prices fall when yields
  rise, so with yields it would have the opposite sign.

Correlation shows that two things move together, but not why. It changes over time, so it is not a
forecast, and it says nothing about size: a small gain on bonds can come with a large loss on
stocks. That is why the average changes of both stand next to each other in the summary.

The history ends on the valuation day. The rule for the answer was set before the result was known.

Run ``python -m bondrisk.equity`` to write ``output/equity.csv`` (every week and the rolling
correlation), ``output/equity_worst.csv`` (the ten worst weeks of WIG20),
``output/equity_summary.csv`` (gains, averages and the answer) and
``output/equity_correlation.csv`` (the whole history, single years, the lowest and highest window).
"""

import math

import numpy as np
import pandas as pd

from bondrisk import curve, data, pricing, risk, var

WINDOW = 52  # weeks in the rolling correlation
WORST = 10  # weeks from which the answer is read
MANY_GAINS, FEW_GAINS = 8, 2  # out of these ten, see ``answer``


# --- Weekly data --------------------------------------------------------------------------


def week_ends(wig20_dates, yield_dates):
    """Last day of every week that has both a WIG20 close and a yield curve.

    When only one of the markets works on Friday, the week ends for both of them on the last day
    they have in common, so both changes always cover the same time. A week without such a day is
    an error, because the next change would cover two weeks.
    """
    common = wig20_dates[wig20_dates.isin(yield_dates)]
    ends = common.groupby(common.dt.to_period("W")).max()
    missing = pd.period_range(ends.index[0], ends.index[-1], freq="W").difference(ends.index)
    if len(missing) > 0:
        raise ValueError(f"no common day in the week from {missing[0].start_time:%Y-%m-%d}")
    return pd.DatetimeIndex(ends)


def weekly_results(portfolio, quotes, wig20, yields):
    """Change in WIG20 and result of the portfolio in every week, both in percent.

    r_A = 100 * (I_w / I_(w-1) - 1)
    r_O = 100 * (V(y_0 + dy_w) - V(y_0)) / V(y_0)

    I_w: close of WIG20 at the end of week w, V: value of today's portfolio in PLN, y_0: today's
    spot rates, dy_w: change in the spot rates from the end of week w - 1 to the end of week w,
    separately for 1, 2, 5 and 10 years. The valuation is ``var.simulate``, the same as in VaR,
    with a week in the place of a month. Later days than the valuation day are not used. A row is
    dated with the last day of its week. The first week has no change, so n weeks give n - 1 rows.
    If the valuation day is not the end of a week, the last row covers only a part of that week.
    """
    today = quotes["quote_date"].iloc[0]
    wig20, yields = data.history_until(wig20, today), data.history_until(yields, today)
    ends = week_ends(wig20["date"], yields["date"])
    closes = wig20[wig20["date"].isin(ends)].set_index("date")["close"]
    changes = var.yield_changes(yields[yields["date"].isin(ends)], 1)

    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    results = var.simulate(portfolio, quotes, spot_curve, changes).sum(axis=1)
    value = risk.risk_table(portfolio, quotes)["value"].sum()
    return pd.DataFrame({
        "wig20_pct": 100 * closes.pct_change().iloc[1:],
        "portfolio_pct": 100 * results / value,
    })


# --- Correlation ----------------------------------------------------------------------------


def correlation(stocks, bonds):
    """Correlation of weekly changes in stocks and in bonds, a number from -1 to +1.

    rho = Cov(r_A, r_O) / (sigma_A * sigma_O)
    Cov = average of (r_A - average of r_A) * (r_O - average of r_O)

    r_A: weekly changes in WIG20, r_O: results of the bond portfolio in the same weeks, sigma_A and
    sigma_O: their standard deviations. Below zero: bonds usually gain when stocks fall, so they
    protect. Above zero: both usually gain or lose together.
    """
    stocks, bonds = np.asarray(stocks, dtype=float), np.asarray(bonds, dtype=float)
    covariance = np.mean((stocks - stocks.mean()) * (bonds - bonds.mean()))
    return float(covariance / (stocks.std() * bonds.std()))


def zero_band(count):
    """Correlations closer to zero than this cannot be told apart from zero.

    band = 2 / sqrt(n)

    n: number of weeks, so 0.28 for 52 weeks and 0.11 for 306. Without any relation the correlation
    of n separate weeks still differs from zero by chance, with a standard deviation of about
    1 / sqrt(n), so it stays within the band in about 95% of cases. One year beyond the band is
    therefore not a proof: among six years at least one gets there by chance in about 25% of cases.
    """
    return 2 / math.sqrt(count)


def relation(rho, count):
    """A correlation from n weeks in words. A value equal to the band is already beyond it."""
    if rho >= zero_band(count):
        return "positive"
    if rho <= -zero_band(count):
        return "negative"
    return "indistinguishable from zero"


def rolling_correlation(weeks, window=WINDOW):
    """Correlation in every window of consecutive weeks, dated with the last week of the window.

    Windows next to each other share 51 of their 52 weeks, so a smooth line of 255 points is only
    about six separate years. For years without common weeks see ``correlation_table``.
    """
    if len(weeks) < window:
        raise ValueError(f"{len(weeks)} weeks are too few for a window of {window}")
    values = []
    for end in range(window, len(weeks) + 1):
        chosen = weeks.iloc[end - window:end]
        values.append(correlation(chosen["wig20_pct"], chosen["portfolio_pct"]))
    return pd.Series(values, index=weeks.index[window - 1:])


def correlation_table(weeks):
    """Correlation for the whole history, every calendar year and three of the rolling windows.

    The whole history is not the average of the years: weeks with large moves count more, and years
    with opposite signs cancel out. A year with few weeks has a wide band.

    The windows are the last one, the lowest one and the highest one. The band is meant for a period
    chosen in advance. The lowest and the highest window are picked from all of them, so they often
    leave the band by chance. ``last_week`` is the last day of the period.
    """
    periods = {"all weeks": weeks}
    periods |= {str(year): chosen for year, chosen in weeks.groupby(weeks.index.year)}
    rolling = rolling_correlation(weeks)
    ends = {"last": rolling.index[-1], "lowest": rolling.idxmin(), "highest": rolling.idxmax()}
    periods |= {f"{name} {WINDOW} weeks": weeks[:end].iloc[-WINDOW:] for name, end in ends.items()}
    rows = []
    for name, chosen in periods.items():
        rho = correlation(chosen["wig20_pct"], chosen["portfolio_pct"])
        rows.append({
            "period": name,
            "last_week": f"{chosen.index[-1]:%Y-%m-%d}",
            "weeks": len(chosen),
            "correlation": rho,
            "band": zero_band(len(chosen)),
            "relation": relation(rho, len(chosen)),
        })
    return pd.DataFrame(rows)


# --- The worst weeks of WIG20 -------------------------------------------------------------------


def worst_weeks(weeks):
    """The ten weeks with the largest falls in WIG20, starting from the worst one."""
    return weeks.nsmallest(WORST, "wig20_pct")


def answer(gains, mean):
    """Does the portfolio usually protect? Read from the ten worst weeks of WIG20.

    gains: number of these weeks in which the portfolio gained, mean: its average result in them.

    * at least 8 gains and an average above zero: it usually protects,
    * at most 2 gains and an average below zero: it usually loses together with stocks,
    * anything else: the data do not settle it.

    Ten weeks are few. With a coin instead of a portfolio, 8 or more gains would still happen in
    5.5% of cases, and 6 or more in 38%.
    """
    if gains >= MANY_GAINS and mean > 0:
        return "usually protects"
    if gains <= FEW_GAINS and mean < 0:
        return "usually loses together with stocks"
    return "not settled by the data"


def summary_table(weeks):
    """The portfolio in the ten worst weeks of WIG20, in all weeks with a fall and in all weeks.

    ``gains`` is the number of weeks with a gain on the portfolio and ``years`` the number of
    different years the weeks come from: ten weeks from one year describe only that year. The two
    averages show if the gain on bonds covered any part of the loss on stocks. The wider groups are
    there for comparison: 6 gains out of 10 are nothing special when the portfolio gains in 60% of
    all weeks. Only the first group has an answer.
    """
    groups = {
        f"{WORST} worst weeks of WIG20": worst_weeks(weeks),
        "all weeks with a fall in WIG20": weeks[weeks["wig20_pct"] < 0],
        "all weeks": weeks,
    }
    rows = []
    for name, chosen in groups.items():
        gains = int((chosen["portfolio_pct"] > 0).sum())
        rows.append({
            "group": name,
            "weeks": len(chosen),
            "years": chosen.index.year.nunique(),
            "gains": gains,
            "gains_pct": 100 * gains / len(chosen),
            "mean_portfolio_pct": chosen["portfolio_pct"].mean(),
            "mean_wig20_pct": chosen["wig20_pct"].mean(),
            "answer": "",
        })
    rows[0]["answer"] = answer(rows[0]["gains"], rows[0]["mean_portfolio_pct"])
    return pd.DataFrame(rows)


# --- Tables -------------------------------------------------------------------------------------


def report(portfolio, quotes, wig20, yields):
    """All tables of this module, keyed by the name of the output file."""
    weeks = weekly_results(portfolio, quotes, wig20, yields)

    def dated(table):
        """The last day of the week as text in the first column."""
        return table.set_index(table.index.strftime("%Y-%m-%d")).reset_index(names="date")

    return {
        "equity.csv": dated(weeks.assign(rolling_correlation=rolling_correlation(weeks))),
        "equity_worst.csv": dated(worst_weeks(weeks)),
        "equity_summary.csv": summary_table(weeks),
        "equity_correlation.csv": correlation_table(weeks),
    }


def main():
    """Compare the portfolio with WIG20, save all tables and print the short ones."""
    yields = data.load_yields(data.DATA_DIR / "yields_pl.csv", data.PL_TENORS)
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    tables = report(data.load_portfolio(), data.load_quotes(), data.load_wig20(), yields)
    for name, table in tables.items():
        table.round(6).to_csv(pricing.OUTPUT_DIR / name, index=False, lineterminator="\n")
        short = len(table) <= 20
        print(f"{name}: {len(table)} rows")
        print(table.round(2).to_string(index=False) if short else "(not printed)", end="\n\n")


if __name__ == "__main__":
    main()
