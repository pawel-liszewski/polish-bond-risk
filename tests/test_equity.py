"""The portfolio next to WIG20: weekly data, correlation and the worst weeks of the index.

All values of the index are invented. The real ones are licensed and stay out of the repository.
"""

import math

import numpy as np
import pandas as pd
import pytest

import test_reference as ref
from bondrisk import data, equity, risk, var
from test_data import local_file
from test_scenarios import sample_inputs
from test_var import JUMPS, invented_history

NO_RELATION = "indistinguishable from zero"
NOT_SETTLED = "not settled by the data"


def weeks_of(stocks, bonds):
    """Weekly changes in percent on consecutive Fridays from 5 January 2024."""
    dates = pd.date_range("2024-01-05", periods=len(stocks), freq="W-FRI")
    return pd.DataFrame({"wig20_pct": stocks, "portfolio_pct": bonds}, index=dates, dtype=float)


def random_weeks(count):
    rng = np.random.default_rng(seed=4)
    stocks = rng.normal(0.3, 2.5, count)
    return weeks_of(stocks, 0.1 * stocks + rng.normal(-0.1, 0.8, count))


def histories(days, closes, rates):
    """Closes of WIG20 and a yield history with the same rate in percent for all maturities."""
    wig20 = pd.DataFrame({"date": days, "close": closes})
    return wig20, pd.DataFrame({"date": days} | dict.fromkeys(data.PL_TENORS, rates))


def invented_wig20(days):
    moves = np.random.default_rng(seed=3).normal(0, 0.012, len(days))
    return pd.DataFrame({"date": days, "close": 2000 * np.cumprod(1 + moves)})


# --- Weekly data --------------------------------------------------------------------------


def test_week_ends_on_the_last_common_day():
    days = pd.Series(pd.bdate_range("2025-12-15", "2026-01-09"))
    holidays = ["2025-12-24", "2025-12-25", "2025-12-26", "2026-01-01"]
    days = days[~days.isin(pd.to_datetime(holidays))]
    # Only the stock exchange is closed on Friday 19 December, only bonds on Friday 9 January.
    ends = equity.week_ends(days[days != "2025-12-19"], days[days != "2026-01-09"])
    # The week over New Year is one week and ends on 2 January.
    expected = ["2025-12-18", "2025-12-23", "2026-01-02", "2026-01-08"]
    assert ends.strftime("%Y-%m-%d").tolist() == expected


def test_week_without_a_common_day_is_rejected():
    days = pd.Series(pd.bdate_range("2026-01-05", "2026-01-23"))
    second_week = days.between("2026-01-12", "2026-01-16")
    early = days.dt.day_of_week < 2
    # In that week stocks have only Monday and Tuesday, and bonds only the other three days.
    with pytest.raises(ValueError, match="no common day in the week from 2026-01-12"):
        equity.week_ends(days[~second_week | early], days[~second_week | ~early])


def test_reference_bond_in_two_weeks():
    # 100 bonds with 3 years left and a yield of 6%. There is no 29 February between the dates, so
    # the times are whole years. Both weeks start from today's price, not from each other.
    terms = {"series": ["PS0327"], "coupon_pct": [5.0], "maturity": pd.to_datetime(["2027-03-01"])}
    portfolio = pd.DataFrame(terms | {"quantity": [100]})
    quotes = pd.DataFrame(terms | {
        "quote_date": pd.to_datetime(["2024-02-28"]),
        "settlement_date": pd.to_datetime(["2024-03-01"]),
        "clean_price": [ref.PRICE_AT_6 / 10], "fixing_yield_pct": [6.0],
    })
    # The values from Monday to Thursday are far away, but only Fridays count.
    days = pd.bdate_range("2024-01-08", "2024-01-26")
    closes = [5000.0] * 4 + [2000.0] + [5000.0] * 4 + [1900.0] + [5000.0] * 4 + [2090.0]
    rates = [9.0] * 4 + [2.0] + [9.0] * 4 + [3.0] + [9.0] * 4 + [2.0]
    weeks = equity.weekly_results(portfolio, quotes, *histories(days, closes, rates))
    assert weeks.index.strftime("%Y-%m-%d").tolist() == ["2024-01-19", "2024-01-26"]
    assert weeks["wig20_pct"].tolist() == pytest.approx([-5, 10])
    expected = [ref.PRICE_CHANGES[dy][0] for dy in (0.01, -0.01)]
    assert weeks["portfolio_pct"].tolist() == pytest.approx(expected, abs=0.005)


def test_correlation_with_yields_has_the_opposite_sign():
    # Stocks rise in the weeks in which yields rise, and the portfolio loses in them.
    moves = np.random.default_rng(seed=5).normal(0, 0.2, 13)  # percentage points
    days = pd.date_range("2025-10-03", periods=14, freq="W-FRI")
    closes, rates = 2000 * np.cumprod([1, *(1 + moves / 10)]), 5 + np.cumsum([0, *moves])
    portfolio, quotes, _ = sample_inputs()
    weeks = equity.weekly_results(portfolio, quotes, *histories(days, closes, rates))
    assert equity.correlation(weeks["wig20_pct"], moves) == pytest.approx(1)
    assert equity.correlation(weeks["wig20_pct"], weeks["portfolio_pct"]) < -0.999


# --- Correlation ----------------------------------------------------------------------------


@pytest.mark.parametrize("stocks, bonds, expected", ref.CORRELATIONS)
def test_reference_correlations(stocks, bonds, expected):
    rho = equity.correlation(stocks, bonds)
    assert rho == pytest.approx(expected, abs=ref.CORRELATION_TOL)


def test_correlation_does_not_depend_on_averages_and_units():
    # The averages in the reference examples are zero, here they are not.
    stocks, bonds = random_weeks(60).to_numpy().T
    rho = equity.correlation(stocks, bonds)
    assert rho == pytest.approx(np.corrcoef(stocks, bonds)[0, 1])
    assert equity.correlation(stocks + 5, 100 * bonds - 3) == pytest.approx(rho)
    assert equity.correlation(stocks, -bonds) == pytest.approx(-rho)


@pytest.mark.parametrize(
    "rho, weeks, words",
    [
        (0.28, 52, "positive"),
        (0.27, 52, NO_RELATION),
        (-0.27, 52, NO_RELATION),
        (-0.28, 52, "negative"),
        (-0.11, 306, NO_RELATION),  # the band is 0.114
        (-0.12, 306, "negative"),
        (0.5, 16, "positive"),  # equal to the band
        (-0.5, 16, "negative"),
    ],
)
def test_correlation_in_words(rho, weeks, words):
    assert equity.relation(rho, weeks) == words


def test_band_when_there_is_no_relation():
    # Six years of random weeks, 1000 times: a year leaves the band in about 5% of cases, and at
    # least one year out of six in about 25%.
    rng = np.random.default_rng(seed=6)
    years = [equity.correlation(*rng.normal(size=(2, 52))) for _ in range(6000)]
    outside = np.abs(years) >= equity.zero_band(52)
    assert outside.mean() == pytest.approx(0.05, abs=0.01)
    assert outside.reshape(1000, 6).any(axis=1).mean() == pytest.approx(0.25, abs=0.03)


def test_rolling_windows():
    weeks = random_weeks(60)
    rolling = equity.rolling_correlation(weeks)
    assert rolling.index.equals(weeks.index[51:])  # the first window ends with the 52nd week
    expected = [weeks.iloc[start:start + 52].corr().iloc[0, 1] for start in range(9)]
    assert rolling.tolist() == pytest.approx(expected)


@pytest.mark.parametrize(
    "week, windows",
    [
        (0, [0]),
        (3, [0, 1, 2, 3]),
        (51, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        (52, [1, 2, 3, 4, 5, 6, 7, 8]),  # the first window does not know the 53rd week
        (59, [8]),
    ],
)
def test_window_depends_only_on_its_own_weeks(week, windows):
    weeks = random_weeks(60)
    before = equity.rolling_correlation(weeks)
    weeks.iloc[week] = [-30.0, 5.0]
    changed = equity.rolling_correlation(weeks) != before
    assert np.flatnonzero(changed).tolist() == windows


def test_rolling_correlation_needs_a_full_window():
    assert len(equity.rolling_correlation(random_weeks(52))) == 1
    with pytest.raises(ValueError, match="51 weeks are too few for a window of 52"):
        equity.rolling_correlation(random_weeks(51))


def test_whole_history_can_hide_two_opposite_years():
    # Bonds go against stocks in 2024 and with them in 2025. The week that ends on 2 January 2026
    # started in 2025 but belongs to 2026. Two weeks always lie on a line and prove nothing.
    moves = np.random.default_rng(seed=7).normal(0, 2.5, 52)
    weeks = weeks_of([*moves, *moves, 1, -1], [*(-0.1 * moves), *(0.1 * moves), -0.1, 0.1])
    table = equity.correlation_table(weeks).set_index("period")
    windows = ["last 52 weeks", "lowest 52 weeks", "highest 52 weeks"]
    assert table.index.tolist() == ["all weeks", "2024", "2025", "2026", *windows]
    end, end_2024, end_2025 = "2026-01-09", "2024-12-27", "2025-12-26"
    assert table["last_week"].tolist() == [end, end_2024, end_2025, end, end, end_2024, end_2025]
    assert table["weeks"].tolist() == [106, 52, 52, 2, 52, 52, 52]
    last = weeks.iloc[-52:].corr().iloc[0, 1]
    expected = [0, -1, 1, -1, last, -1, 1]
    assert table["correlation"].tolist() == pytest.approx(expected, abs=0.01)
    assert table["band"].tolist() == pytest.approx([2 / math.sqrt(n) for n in table["weeks"]])
    words = [NO_RELATION, "negative", "positive", NO_RELATION, "positive", "negative", "positive"]
    assert table["relation"].tolist() == words


# --- The worst weeks of WIG20 -------------------------------------------------------------------


@pytest.fixture
def by_hand():
    """Fourteen weeks: ten large falls, a small one, no change and two rises."""
    rows = [
        ("2021-03-05", -1, -5),  # a fall, but not among the ten worst
        ("2021-06-04", 3, -9),  # the worst week of the portfolio is a good one for stocks
        ("2022-02-25", -12, 0.5),
        ("2022-03-04", -2, 0.4),
        ("2022-06-24", -3, -0.1),
        ("2023-03-31", 0, 1),  # no change is not a fall
        ("2024-08-02", -4, 0.6),
        ("2024-11-08", -5, 0.2),
        ("2025-04-11", -10, -0.2),
        ("2025-05-09", -6, -0.4),
        ("2025-08-01", -7, 0.3),
        ("2026-02-13", -8, 0.1),
        ("2026-03-06", -9, 0),  # a result of zero is not a gain
        ("2026-03-20", 2, 0.7),
    ]
    dates, stocks, bonds = zip(*rows)
    return weeks_of(stocks, bonds).set_index(pd.to_datetime(list(dates)))


def test_worst_weeks_are_chosen_by_wig20(by_hand):
    worst = equity.worst_weeks(by_hand)
    assert worst["wig20_pct"].tolist() == [-12, -10, -9, -8, -7, -6, -5, -4, -3, -2]
    assert worst["portfolio_pct"].tolist() == [0.5, -0.2, 0, 0.1, 0.3, -0.4, 0.2, 0.6, -0.1, 0.4]
    assert worst.index[0] == pd.Timestamp("2022-02-25")


def test_summary_by_hand(by_hand):
    table = equity.summary_table(by_hand).set_index("group")
    names = ["10 worst weeks of WIG20", "all weeks with a fall in WIG20", "all weeks"]
    assert table.index.tolist() == names
    assert table["weeks"].tolist() == [10, 11, 14]
    assert table["years"].tolist() == [4, 5, 6]
    assert table["gains"].tolist() == [6, 6, 8]
    assert table["gains_pct"].tolist() == pytest.approx([60, 600 / 11, 800 / 14])
    assert table["mean_portfolio_pct"].tolist() == pytest.approx([0.14, -3.6 / 11, -10.9 / 14])
    assert table["mean_wig20_pct"].tolist() == pytest.approx([-6.6, -67 / 11, -62 / 14])
    assert table["answer"].tolist() == [NOT_SETTLED, "", ""]


@pytest.mark.parametrize(
    "gains, mean, expected",
    [
        (10, 0.5, "usually protects"),
        (8, 0.01, "usually protects"),
        (8, 0, NOT_SETTLED),
        (8, -0.01, NOT_SETTLED),  # two large losses outweigh eight small gains
        (7, 0.5, NOT_SETTLED),
        (3, -0.5, NOT_SETTLED),
        (2, 0.01, NOT_SETTLED),
        (2, 0, NOT_SETTLED),
        (2, -0.01, "usually loses together with stocks"),
        (0, -0.5, "usually loses together with stocks"),
    ],
)
def test_answer_follows_the_rule(gains, mean, expected):
    assert equity.answer(gains, mean) == expected


@pytest.mark.parametrize(
    "sign, expected", [(-1, "usually protects"), (1, "usually loses together with stocks")]
)
def test_answer_comes_only_from_the_ten_worst_weeks(by_hand, sign, expected):
    by_hand["portfolio_pct"] = sign * by_hand["wig20_pct"] / 10
    # The eleventh fall has a huge result of the other kind, which changes the average of all falls.
    by_hand.loc["2021-03-05", "portfolio_pct"] = sign * 50
    assert equity.summary_table(by_hand)["answer"].tolist() == [expected, "", ""]


@pytest.mark.parametrize("gains, chance", [(8, 0.055), (6, 0.38)])
def test_chance_of_many_gains_with_a_coin(gains, chance):
    ways = sum(math.comb(equity.WORST, count) for count in range(gains, equity.WORST + 1))
    assert ways / 2**equity.WORST == pytest.approx(chance, abs=0.005)


# --- The whole report -----------------------------------------------------------------------------


def plain_week_ends(days):
    """The last day of every week, written out again with the ISO calendar."""
    last = {}
    for day in sorted(days):
        last[day.isocalendar()[:2]] = day
    return list(last.values())


def test_report():
    portfolio, quotes, spot_curve = sample_inputs()
    yields = invented_history()
    # The markets have different holidays: stocks every seventh day, bonds every eleventh one.
    wig20 = invented_wig20(yields["date"][yields.index % 7 != 3])
    yields = yields[yields.index % 11 != 5]
    tables = equity.report(portfolio, quotes, wig20, yields)

    # Everything again from the inputs, up to the valuation day (5 January 2026).
    closes = wig20.set_index("date")["close"][:"2026-01-05"]
    rates = yields.set_index("date")[data.PL_TENORS][:"2026-01-05"] / 100
    ends = plain_week_ends(set(closes.index) & set(rates.index))
    assert len({day.day_of_week for day in ends}) > 1  # some weeks end before Friday
    closes, rates = closes[ends].to_numpy(), rates.loc[ends].to_numpy()
    changes = pd.DataFrame(rates[1:] - rates[:-1], columns=data.PL_TENORS)
    results = var.simulate(portfolio, quotes, spot_curve, changes).sum(axis=1).to_numpy()
    stocks = 100 * (closes[1:] - closes[:-1]) / closes[:-1]
    bonds = 100 * results / risk.risk_table(portfolio, quotes)["value"].sum()

    weeks = tables["equity.csv"]
    assert weeks["date"].tolist() == [f"{day:%Y-%m-%d}" for day in ends[1:]]
    assert weeks["wig20_pct"].tolist() == pytest.approx(stocks.tolist())
    assert weeks["portfolio_pct"].tolist() == pytest.approx(bonds.tolist())
    rolling = weeks["rolling_correlation"]
    assert rolling.isna().tolist() == [True] * 51 + [False] * (len(stocks) - 51)
    assert rolling[51] == pytest.approx(np.corrcoef(stocks[:52], bonds[:52])[0, 1])

    order = np.argsort(stocks)[:10]
    worst = tables["equity_worst.csv"]
    assert worst["date"].tolist() == weeks["date"][order].tolist()
    assert worst["wig20_pct"].tolist() == pytest.approx(stocks[order].tolist())
    assert worst["portfolio_pct"].tolist() == pytest.approx(bonds[order].tolist())

    summary, falls = tables["equity_summary.csv"], stocks < 0
    groups = [bonds[order], bonds[falls], bonds]
    assert summary["weeks"].tolist() == [10, falls.sum(), len(stocks)]
    assert summary["gains"].tolist() == [(group > 0).sum() for group in groups]
    assert summary["mean_portfolio_pct"].tolist() == pytest.approx([g.mean() for g in groups])

    periods = tables["equity_correlation.csv"].set_index("period")
    rhos = periods["correlation"]
    assert rhos["all weeks"] == pytest.approx(np.corrcoef(stocks, bonds)[0, 1])
    picked = [rolling.iloc[-1], rolling.min(), rolling.max()]
    assert rhos.iloc[-3:].tolist() == pytest.approx(picked)
    ends = [weeks["date"].iloc[-1], *weeks["date"][[rolling.idxmin(), rolling.idxmax()]]]
    assert periods["last_week"].iloc[-3:].tolist() == ends


def test_later_days_and_jumps_inside_a_week_change_nothing():
    portfolio, quotes, _ = sample_inputs()
    yields = invented_history()  # it goes beyond the valuation day
    wig20 = invented_wig20(yields["date"])
    expected = equity.report(portfolio, quotes, wig20, yields)
    until = [data.history_until(history, "2026-01-05") for history in (wig20, yields)]
    assert len(until[0]) < len(wig20)
    # All four jump days are Mondays or Wednesdays, so none of them ends a week.
    without_jumps = wig20, data.drop_days(yields, JUMPS)
    for inputs in (until, without_jumps):
        tables = equity.report(portfolio, quotes, *inputs)
        for name, table in expected.items():
            pd.testing.assert_frame_equal(tables[name], table)


# --- Real data ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    """Portfolio, quotes, WIG20 and yields; skipped where the real data are missing."""
    wig20 = data.load_wig20(local_file("wig20.csv"))
    quotes = data.load_quotes(local_file("quotes.csv"))
    yields = data.load_yields(local_file("yields_pl.csv"), data.PL_TENORS)
    return data.load_portfolio(), quotes, wig20, yields


def test_real_weeks(real):
    tables = equity.report(*real)
    weeks = tables["equity.csv"]
    assert len(weeks) == 306
    assert weeks["date"].iloc[[0, -1]].tolist() == ["2021-01-15", "2026-11-20"]
    periods = tables["equity_correlation.csv"].set_index("period")["weeks"]
    assert periods[[str(year) for year in range(2021, 2027)]].sum() == periods["all weeks"] == 306


def test_real_jump_days_do_not_change_weekly_data(real):
    portfolio, quotes, wig20, yields = real
    without_jumps = data.drop_days(yields, JUMPS)
    weeks = equity.weekly_results(portfolio, quotes, wig20, without_jumps)
    pd.testing.assert_frame_equal(weeks, equity.weekly_results(*real))


def test_real_correlation_with_yields_has_the_opposite_sign(real):
    # The same size with the other sign, when single maturities are weighted by DV01.
    portfolio, quotes, wig20, yields = real
    weeks = equity.weekly_results(*real)
    ends = equity.week_ends(wig20["date"], yields["date"])
    changes = var.yield_changes(yields[yields["date"].isin(ends)], 1)
    years = (portfolio["maturity"] - quotes["settlement_date"].iloc[0]).dt.days / 365
    dv01s = risk.risk_table(portfolio, quotes)["position_dv01"]
    moves = var.weighted_change(changes, years, dv01s)
    rho = equity.correlation(weeks["wig20_pct"], weeks["portfolio_pct"])
    assert equity.correlation(weeks["wig20_pct"], moves) == pytest.approx(-rho, abs=0.02)
