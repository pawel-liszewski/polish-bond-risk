"""Texts of the dashboard: where every number in a sentence comes from, and if the sentence is true.

The templates in ``web/`` have no results in them, only sentences with gaps such as ``$duration``.
``CELLS`` says which cell of which table fills a gap, and ``other_texts`` fills gaps that need a
name, a date, a word or one step of arithmetic. The words around a number can also become false when
the data change. ``check_sentences`` tests them and stops the work if one is no longer true.
``event_texts`` adds sentences about events that are not in our data.

``tables`` always means the tables from ``dashboard.read``.
"""

import math
from itertools import pairwise

from bondrisk import charts, curve, equity, pricing, scenarios, summary, tabs, var
from bondrisk.words import bond_of, day, in_words, listed, ordinal, period, show, times

# The slider. One position is 0.25 pp, as in ``scenarios.GRID``. Scenarios and One-year return use
# the whole grid, and Overview stops earlier.
REACH = 2  # pp up and down on Overview
START = 1  # pp, the first position

WHOLE = "PORTFOLIO"

# Bonds from the examples on the page. Which ones they are depends on the data.
LONGEST, SHORTEST, ABOVE_PAR = "the longest bond", "the shortest bond", "the most expensive bond"

# Names of rows that are used more than once
MONTHLY, FAR = ("main", 95), ("main", 99)
DAILY = (f"daily, last {var.WINDOW} days", 95)
TESTED = ("main", "all days")
UP, DOWN = (1, WHOLE), (-1, WHOLE)
NO_MOVE = "curve unchanged"
STEEPER, FLATTER = "bear steepening", "bear flattening"
MARCH = f"{scenarios.SPREAD_BOND} yield to maturity"
ROLLING = f"last {equity.WINDOW} weeks"
WORST_WEEKS = f"{equity.WORST} worst weeks of WIG20"
BY_CHANCE = "indistinguishable from zero"
ALMOST_NOTHING = 0.1  # percent of the value of the bonds

# Where the numbers on the page come from. Gap: table, row, column and format. A number has a sign
# only if its format has a plus, because in most sentences the words already say "loss" or "rise".
CELLS = {
    "value": ("risk", WHOLE, "value", ",.0f"),
    "duration": ("risk", WHOLE, "modified_duration", ".2f"),
    "duration_short": ("risk", WHOLE, "modified_duration", ".1f"),
    "convexity": ("risk", WHOLE, "convexity", ".1f"),
    "dv01": ("risk", WHOLE, "position_dv01", ",.1f"),
    "longest_macaulay": ("risk", LONGEST, "macaulay_duration", ".2f"),
    "longest_modified": ("risk", LONGEST, "modified_duration", ".2f"),
    "longest_fall": ("risk", LONGEST, "modified_duration", ".1f"),
    "shortest_fall": ("risk", SHORTEST, "modified_duration", ".1f"),
    "longest_dv01": ("risk", LONGEST, "position_dv01", ",.1f"),
    "longest_share": ("risk", LONGEST, "dv01_share_pct", ".0f"),
    "longest_value_share": ("risk", LONGEST, "value_share_pct", ".0f"),
    "longest_years": ("pricing", LONGEST, "years_to_maturity", ".1f"),
    "longest_clean": ("pricing", LONGEST, "clean_price", ",.2f"),
    "longest_accrued": ("pricing", LONGEST, "accrued_interest", ",.2f"),
    "longest_dirty": ("pricing", LONGEST, "dirty_price", ",.2f"),
    "longest_yield": ("pricing", LONGEST, "ytm_pct", ".2f"),
    "above_par_clean": ("pricing", ABOVE_PAR, "clean_price", ",.2f"),
    "average_yield": ("break_even", WHOLE, "ytm_pct", ".2f"),
    "duration_after": ("break_even", WHOLE, "modified_duration_after", ".2f"),
    "break_even_formula": ("break_even", WHOLE, "break_even_pp", ".1f"),
    "quick_break_even": ("break_even", WHOLE, "break_even_pp", ".2f"),
    "break_even": ("break_even", WHOLE, "full_break_even_pp", ".2f"),
    "break_even_signed": ("break_even", WHOLE, "full_break_even_pp", "+.2f"),
    "longest_break_even": ("break_even", LONGEST, "full_break_even_pp", ".1f"),
    "longest_cushion": ("break_even", LONGEST, "full_break_even_pp", ".2f"),
    "return_pct": ("returns", NO_MOVE, "result_pct", ".2f"),
    "year_result": ("returns", NO_MOVE, "result", ",.0f"),
    "year_coupons": ("returns", NO_MOVE, "coupon", ",.0f"),
    "pull_to_par": ("returns", NO_MOVE, "pull_to_par", ",.0f"),
    "roll_down": ("returns", NO_MOVE, "roll_down", ",.0f"),
    "result_at_2": ("returns_grid", 2, "result", ",.0f"),
    "rate_1": ("curve_yearly", 1, "spot_pct", ".2f"),
    "rate_2": ("curve_yearly", 2, "spot_pct", ".2f"),
    "forward_2": ("curve_yearly", 2, "forward_pct", ".2f"),
    "up_duration": ("scenarios_grid", UP, "from_duration", ",.0f"),
    "up_convexity": ("scenarios_grid", UP, "from_convexity", ",.0f"),
    "up_total": ("scenarios_grid", UP, "change", ",.0f"),
    "down_total": ("scenarios_grid", DOWN, "change", ",.0f"),
    "steepening_loss": ("scenarios", STEEPER, "change", ",.0f"),
    "flattening_loss": ("scenarios", FLATTER, "change", ",.0f"),
    "march_loss": ("scenarios", "March 2026", "change", ",.0f"),
    "march_loss_pct": ("scenarios", "March 2026", "change_pct", ".1f"),
    "polish_rise": ("spread", MARCH, "polish_change_bp", ".0f"),
    "bund_rise": ("spread", MARCH, "bund_change_bp", ".0f"),
    "spread_rise": ("spread", MARCH, "spread_change_bp", ".0f"),
    "var_95": ("var", MONTHLY, "var", ",.0f"),
    "var_95_pct": ("var", MONTHLY, "var_pct", ".1f"),
    "es_95": ("var", MONTHLY, "es", ",.0f"),
    "months": ("var", MONTHLY, "windows", ",.0f"),
    "worst_months": ("var", MONTHLY, "worst", ",.0f"),
    "var_99": ("var", FAR, "var", ",.0f"),
    "worst_months_99": ("var", FAR, "worst", ",.0f"),
    "daily_var": ("var", DAILY, "var", ",.0f"),
    "window": ("var", DAILY, "windows", ",.0f"),
    "worst_days": ("var", DAILY, "worst", ",.0f"),
    "tested_days": ("backtest_years", TESTED, "days", ",.0f"),
    "exceeded": ("backtest_years", TESTED, "exceedances", ",.0f"),
    "expected": ("backtest_years", TESTED, "expected", ",.0f"),
    "rolling_weeks": ("equity_correlation", ROLLING, "weeks", ",.0f"),
    "band": ("equity_correlation", ROLLING, "band", ".2f"),
    "whole_correlation": ("equity_correlation", "all weeks", "correlation", "+.2f"),
    "whole_band": ("equity_correlation", "all weeks", "band", ".2f"),
    "worst_weeks_count": ("equity_summary", WORST_WEEKS, "weeks", ",.0f"),
    "worst_weeks_gains": ("equity_summary", WORST_WEEKS, "gains", ",.0f"),
    "stocks_in_worst_weeks": ("equity_summary", WORST_WEEKS, "mean_wig20_pct", "+.1f"),
    "bonds_in_worst_weeks": ("equity_summary", WORST_WEEKS, "mean_portfolio_pct", "+.2f"),
    "actual": ("explain", "actual result", "amount", ",.0f"),
    "unexplained": ("explain", "unexplained", "amount", ",.0f"),
    "explain_limit": ("explain", "limit", "amount", ",.0f"),
    "curve_bonds": ("summary", "bonds on the curve", "number", ".0f"),
    "fixing_bp": ("summary", "largest difference from the fixing", "number", ".1f"),
    "exact_fixing_bp": ("summary", "largest difference from the fixing", "number", ".2f"),
    "compared_bonds": ("summary", "bonds compared with the fixing", "number", ".0f"),
    "reference_bp": ("summary", "average difference from the reference curve", "number", ".1f"),
    "largest_reference_bp": (
        "summary", "largest difference from the reference curve", "number", ".1f",
    ),
    "compared_from": ("summary", "first year compared with the reference curve", "number", ".0f"),
    "compared_to": ("summary", "last year compared with the reference curve", "number", ".0f"),
    "curve_rise": ("summary", "rise of the curve", "number", ".1f"),
    "zero_shift": ("summary", "shift with a zero one-year result", "number", ".1f"),
    "roll_down_room": ("summary", "room from roll-down", "number", ".2f"),
    "worst_month_loss": ("summary", "worst month, result", "number", ",.0f"),
    "strongest_year": ("summary", "year with the highest correlation", "number", ".0f"),
    "rest_correlation": ("summary", "correlation without this year", "number", "+.2f"),
    "windows": ("summary", "52-week correlations", "number", ",.0f"),
    "windows_by_chance": ("summary", "52-week correlations by chance", "number", ",.0f"),
}

# The number of tests on Checks, rounded down to fifty. The page cannot count them, so it is written
# here, and test_page.py fails when there are fewer.
TESTS = 500


# --- Small helpers -------------------------------------------------------------------------------


def by_maturity(portfolio):
    """Names of the bonds from the shortest to the longest."""
    return portfolio.sort_values("maturity")["series"].tolist()


def named_bonds(tables, portfolio):
    """Names of the bonds from the examples, keyed by the words used in ``CELLS``."""
    bonds = by_maturity(portfolio)
    most_expensive = tables["pricing"]["clean_price"].idxmax()
    return {LONGEST: bonds[-1], SHORTEST: bonds[0], ABOVE_PAR: most_expensive}


def exceedances(tables):
    """Days with a loss larger than the daily VaR in every year of the backtest."""
    return single_years(tables["backtest_years"].loc["main"])["exceedances"]


def single_years(table):
    """Rows of a table that are named by one year, without totals and single months."""
    return table[table.index.str.fullmatch(r"\d{4}")]


def return_sources(tables):
    """Coupons, pull to par and roll-down for an unchanged curve, in percent of the value."""
    unchanged = tables["returns"].loc[NO_MOVE]
    return 100 * unchanged[["coupon", "pull_to_par", "roll_down"]] / unchanged["value"]


def growing(values):
    """Whether each value is larger than the one before it."""
    return all(earlier < later for earlier, later in pairwise(values))


def formula_error(tables):
    """The largest error of the quick formula in PLN, when all rates move together by up to 2 pp.

    The formula is duration and convexity together, and the error is its distance from the full
    valuation in ``scenarios_grid``.
    """
    near = tables["scenarios_grid"].loc[-REACH:REACH].xs(WHOLE, level="series")
    return (near["from_duration"] + near["from_convexity"] - near["change"]).abs().max()


def shape_errors(tables):
    """Errors of the quick formula in PLN when one end of the curve moves, without signs.

    Returns the two errors and the number written on the page: their average with two digits that
    matter, for example 1,500 for 1,480 and 1,530.
    """
    errors = tables["scenarios"].loc[[STEEPER, FLATTER], "error"].abs()
    return errors, round(float(f"{errors.mean():.1e}"))


def worst_months_by_year(tables):
    """How many of the results beyond the monthly VaR 95% ended in every year."""
    periods = tables["var_periods"].loc[[MONTHLY[1]]]
    return periods["windows"].groupby(periods["last_end"].str[:4]).sum()


def worst_weeks_in_two_parts(tables):
    """The worst weeks for stocks from the year that has most of them, and all the others.

    Returns the year and the results of my bonds in both parts, in percent.
    """
    results, years = (tables["equity_worst"][name] for name in ("portfolio_pct", "date"))
    years = years.str[:4]
    year = years.mode()[0]
    return year, results[years == year], results[years != year]


# --- Are the sentences true? ---------------------------------------------------------------------


def claims(tables, portfolio):
    """What the words of the page say about the data, and whether it is true.

    "Lending for longer pays more" is written by hand, so no number on the page would show that it
    is false for another portfolio or another day.
    """
    return (
        overview_claims(tables, portfolio) | portfolio_and_curve_claims(tables, portfolio)
        | scenario_claims(tables, portfolio) | one_year_claims(tables, portfolio)
        | risk_claims(tables) | stock_claims(tables) | check_claims(tables, portfolio)
    )


def overview_claims(tables, portfolio):
    """Sentences on Overview and in the panel."""
    bonds, longest = by_maturity(portfolio), named_bonds(tables, portfolio)[LONGEST]
    held, priced = tables["risk"].loc[bonds], tables["pricing"].loc[bonds]
    break_even = tables["break_even"].loc[bonds, "full_break_even_pp"]
    payments = tables["payments"]
    earlier = payments[payments["series"] == longest]["years"].iloc[:-1].max()

    grid = tables["scenarios_grid"]
    whole = grid.xs(WHOLE, level="series").drop(index=0)
    rest = whole["change"] - whole["from_duration"]
    moves = [grid.loc[shift].loc[bonds].abs() for shift in whole.index]

    years = single_years(tables["equity_correlation"])
    standing_out = years["relation"].ne(BY_CHANCE).sum()
    facts = tables["summary"]

    return {
        "I hold the same number of each bond": portfolio["quantity"].nunique() == 1,
        "all payments come in the next ten years": priced["years_to_maturity"].max() <= 10,
        "the longer the bond, the larger the loss or the gain":
            all(growing(move["change"]) and growing(move["change_pct"]) for move in moves),
        "the longer I wait for the money, the higher the duration":
            growing(held["modified_duration"]),
        "duration makes losses look bigger and gains smaller": rest.min() > 0,
        "convexity explains a part of the difference":
            0 < whole.at[UP[0], "from_convexity"] < rest[UP[0]],
        "the longest bond carries more of the risk than of the value":
            held.at[longest, "dv01_share_pct"] > held.at[longest, "value_share_pct"],
        "the longest bond costs less than its face value, another one more":
            priced.at[longest, "clean_price"] < pricing.FACE < priced["clean_price"].max(),
        "the longest bond has the smallest break-even": break_even.idxmin() == longest,
        "lending for longer pays more": growing(tables["curve_yearly"]["spot_pct"]),
        "only the last payment of the longest bond has no rate yet":
            earlier < facts.at["point before the longest bond", "number"],
        "a repeat of March 2026 would cost money":
            tables["scenarios"].at["March 2026", "change"] < 0,
        "in March 2026 both yields rose and the spread widened":
            tables["spread"].loc[MARCH].min() > 0,
        "coupons, pull to par and roll-down are all gains": return_sources(tables).min() > 0,
        "my history and the weeks with WIG20 start in the same year":
            facts.at["first day of the history", "date"].startswith(years.index[0]),
        "only some years stand out": 2 <= standing_out < len(years),
        "the daily VaR failed at least once in every year": exceedances(tables).min() > 0,
        "I can't say these bonds protect you when stocks fall":
            tables["equity_summary"].at[WORST_WEEKS, "answer"] == "not settled by the data",
        "in the real month the portfolio earned money":
            tables["explain"].at["actual result", "amount"] > 0,
        "no coupon was paid in the real month":
            tables["explain_bonds"].at[WHOLE, "cash_coupon"] == 0,
    }


def portfolio_and_curve_claims(tables, portfolio):
    """Sentences on Portfolio and Yield curve."""
    two_longest = tables["risk"].loc[by_maturity(portfolio)[-2:]]
    facts, moves = tables["summary"]["number"], tables["curve_yearly"]["forward_pct"].diff()
    dip = facts["year of the dip"]
    return {
        "at most one bond repays in a year": portfolio["maturity"].dt.year.is_unique,
        "the two longest bonds are a third of the money and over half of the risk":
            abs(two_longest["value_share_pct"].sum() - 100 / 3) < 3
            and two_longest["dv01_share_pct"].sum() > 50,
        "the forward rate dips in one year, and on a smooth curve it doesn't":
            moves[dip] < 0 < moves.get(dip + 1, 0)
            and facts["reference curve in the year of the dip"] > 0,
        "the average difference from an independent curve is within my limit":
            facts["average difference from the reference curve"] <= curve.AVERAGE_LIMIT_BP,
    }


def scenario_claims(tables, portfolio):
    """Sentences on Scenarios."""
    whole = tables["scenarios_grid"].xs(WHOLE, level="series")
    change, bend = whole["change"], whole["from_convexity"]
    gap, up, down = change - whole["from_duration"], UP[0], DOWN[0]
    advantage = change[down] + change[up]  # the gain is positive and the loss is negative
    errors, average = shape_errors(tables)
    march, facts = tables["spread"].loc[MARCH], tables["summary"]["number"]
    return {
        "a fall in yields helps me more than a rise hurts":
            all(change[-shift] > -change[shift] for shift in change.index if shift > 0),
        "the difference between the gain and the loss comes from convexity":
            abs(advantage - bend[down] - bend[up]) < 0.05 * advantage,
        "the gap between the dashed line and the edge of the colour is mostly convexity":
            all(abs(gap[shift] - bend[shift]) < gap[shift] / 2 for shift in (-3, -2, -1, 1, 2, 3)),
        "the quick formula is off by about the same amount for both ends of the curve":
            (errors - average).abs().max() < 0.1 * average,
        "the quick formula misses much more when the curve changes shape":
            errors.min() > 5 * formula_error(tables),
        "steepening and flattening cost money":
            tables["scenarios"].loc[[STEEPER, FLATTER], "change"].max() < 0,
        "in March 2026 Polish yields rose much more than German ones":
            march["polish_change_bp"] > 2 * march["bund_change_bp"],
        "some of my bonds weren't quoted in March 2026":
            2 <= facts["bonds not quoted in March 2026"] < len(portfolio),
    }


def one_year_claims(tables, portfolio):
    """Sentences on One-year return."""
    break_even = tables["break_even"].loc[by_maturity(portfolio)]
    unchanged, results = tables["returns"].loc[NO_MOVE], tables["returns_grid"]["result"]
    facts, end = tables["summary"]["number"], tabs.END
    later = facts["shift with a zero one-year result"]
    later -= tables["break_even"].at[WHOLE, "full_break_even_pp"]
    return {
        "the longest bond pays the highest yield":
            break_even["ytm_pct"].idxmax() == break_even.index[-1],
        "only the shortest bond has so little time left that its bar is cut":
            break_even.index[break_even["short_maturity"]].tolist() == [break_even.index[0]],
        "after a year every bond rolls down to a lower yield":
            tables["returns_bonds"]["roll_down"].loc[NO_MOVE].min() > 0,
        "most of the one-year result is coupons": unchanged["coupon"] > unchanged["result"] / 2,
        "roll-down explains why the chart crosses zero after the break-even":
            abs(later - facts["room from roll-down"]) < 0.02,
        "I still earn money at +2 pp, and the chart crosses zero before its end":
            results[2] > 0 > results[end],
    }


def risk_claims(tables):
    """Sentences on Risk."""
    by_year = worst_months_by_year(tables)
    far = tables["var_periods"].loc[[FAR[1]], "last_end"].str[:4]
    tested = tables["backtest_years"].loc["main"]
    whole, years = tested.loc["all days"], single_years(tested)
    # The number of failures is random. If every day had the same chance p, its standard deviation
    # would be the square root of n * p * (1 - p).
    chance = whole["expected"] / whole["days"]
    deviation = math.sqrt(whole["expected"] * (1 - chance))
    times_expected = years["exceedances"] / years["expected"]
    return {
        "the results beyond the VaR 99% all come from one year": far.nunique() == 1,
        "most of the results beyond the VaR 95% come from one year":
            by_year.max() > by_year.sum() / 2,
        "the daily VaR failed about as often as it should":
            abs(whole["exceedances"] - whole["expected"]) <= 2 * deviation,
        "the daily VaR didn't fail evenly":
            times_expected[years["exceedances"].idxmax()] >= 1.5 and times_expected.min() <= 0.5,
    }


def stock_claims(tables):
    """Sentences on Bonds vs stocks."""
    whole, facts = tables["equity_correlation"].loc["all weeks"], tables["summary"]["number"]
    years = single_years(tables["equity_correlation"])
    rest = facts["correlation without this year"]
    _, in_year, others = worst_weeks_in_two_parts(tables)
    return {
        "the correlation of the whole history is above what could be chance":
            whole["relation"] == "positive",
        "most of the correlation comes from one year, and without it it's as good as zero":
            rest < whole["correlation"] / 2 and abs(rest) < facts["band without this year"],
        "in the worst weeks for stocks my bonds changed by almost nothing on average":
            abs(tables["equity_summary"].at[WORST_WEEKS, "mean_portfolio_pct"]) < ALMOST_NOTHING,
        "most of the worst weeks were in one year, and my bonds mostly lost in them":
            len(in_year) > len(others) and (in_year > 0).sum() < len(in_year) / 2,
        "in the other worst weeks my bonds gained every time":
            len(others) > 0 and others.min() > 0,
        "in the years that stand out bonds and stocks moved together":
            not years["relation"].eq("negative").any(),
    }


def check_claims(tables, portfolio):
    """Sentences on Checks, also the word "passed" in its table."""
    facts, amount = tables["summary"]["number"], tables["explain"]["amount"]
    longest = named_bonds(tables, portfolio)[LONGEST]
    return {
        "the yields of all my bonds fell in the real month":
            tables["explain_bonds"]["yield_change"].min() > 0,
        "my yields differ from the fixing only by its rounding":
            facts["largest difference from the fixing"] <= summary.FIXING_ROUNDING_BP,
        "the largest difference from an independent curve is within my limit":
            facts["largest difference from the reference curve"] <= curve.LARGEST_LIMIT_BP,
        "the unexplained part is within its limit": abs(amount["unexplained"]) <= amount["limit"],
        "the curve ends with my longest bond":
            facts["last point of the curve"] <= tables["pricing"].at[longest, "years_to_maturity"],
    }


def check_sentences(tables, portfolio):
    """Raise ValueError when a sentence is false for these data. A person has to change it."""
    wrong = [sentence for sentence, holds in claims(tables, portfolio).items() if not holds]
    if wrong:
        raise ValueError(f"not true for these data, change the text of the page: {wrong}")


# --- Texts for the gaps --------------------------------------------------------------------------


def cell_texts(tables, portfolio):
    """Texts for the gaps listed in ``CELLS``."""
    names, texts = named_bonds(tables, portfolio), {}
    for gap, (table, row, column, spec) in CELLS.items():
        value = tables[table].at[names.get(row, row), column]
        texts[gap] = show(value if "+" in spec else abs(value), spec)
    return texts


def other_texts(tables, portfolio):
    """Texts for gaps that need a name, a date, a word or one step of arithmetic."""
    names = named_bonds(tables, portfolio)
    longest = names[LONGEST]
    bond = portfolio.set_index("series").loc[longest]
    priced = tables["pricing"].loc[longest]
    count = in_words(len(portfolio))
    payments = (tables["payments"]["series"] == longest).sum()

    rates = tables["curve_yearly"]["spot_pct"]
    first, before, last = rates.index[0], rates.index[-2], rates.index[-1]
    parts, up = return_sources(tables), tables["scenarios_grid"].loc[UP]

    exceeded = exceedances(tables)
    worst = tables["equity_worst"]["portfolio_pct"]
    years = single_years(tables["equity_correlation"])
    missed = abs(tables["explain"].at["unexplained / actual result", "amount"])
    dates = tables["summary"]["date"]
    return {
        # the portfolio and the dates
        "face": show(pricing.FACE, ",.0f"),
        "quantity": show(portfolio["quantity"].iloc[0], ","),
        "bond_count": count,
        "bond_count_capital": count.capitalize(),
        "valuation_day": day(dates["valuation day"]),
        "history_year": dates["first day of the history"][:4],
        "explain_period": period(dates["valuation day"], dates["later fixing"]),
        # bonds from the examples
        "longest": longest,
        "shortest": names[SHORTEST],
        "above_par": names[ABOVE_PAR],
        "longest_year": f"{bond['maturity']:%Y}",
        "longest_month": f"{bond['maturity']:%B}",
        "longest_rate": show(bond["coupon_pct"], ".2f"),
        "longest_coupon": show(bond["coupon_pct"] / 100 * pricing.FACE, ",.2f"),
        "longest_payments": in_words(payments),
        "longest_growth": show(1 + priced["ytm_pct"] / 100, ".4f"),
        "longest_climb": show(pricing.FACE - priced["clean_price"], ",.2f"),
        # the curve
        "first_year": show(first, ""),
        "last_year": show(last, ""),
        "last_year_word": in_words(last),
        "last_year_bond": bond_of(last),
        "year_before": show(before, ""),
        "year_before_bond": bond_of(before),
        "rate_last": show(rates[last], ".2f"),
        "rate_before": show(rates[before], ".2f"),
        # results and risk
        "coupons_pct": show(parts["coupon"], ".1f"),
        "pull_to_par_pct": show(parts["pull_to_par"], ".1f"),
        "roll_down_pct": show(parts["roll_down"], ".1f"),
        "up_rest": show(round(up["change"]) - round(up["from_duration"]), ","),
        "polish_rise_pp": show(tables["spread"].at[MARCH, "polish_change_bp"] / 100, ".2f"),
        "var_place": ordinal(tables["var"].at[MONTHLY, "worst"]),
        "window_and_one": show(tables["var"].at[DAILY, "windows"] + 1, ","),
        "most_exceeded": in_words(exceeded.max()),
        "most_exceeded_year": exceeded.idxmax(),
        "least_exceeded": in_words(exceeded.min()),
        "least_exceeded_year": exceeded.idxmin(),
        "unexplained_limit": show(math.floor(missed) + 1, ","),
        # stocks
        "worst_weeks": in_words(len(worst)),
        "weeks_gained": times((worst > 0).sum()),
        "weeks_lost": times((worst < 0).sum()),
        "standing_out": listed(years.index[years["relation"] != BY_CHANCE]),
    }


def tab_texts(tables, portfolio):
    """The same for the tabs Portfolio, Yield curve, Scenarios and One-year return."""
    bonds, facts = by_maturity(portfolio), tables["summary"]["number"]
    held, paid = tables["risk"].loc[bonds], tables["payments_yearly"].sum()
    smallest, largest = held["value_share_pct"].min(), held["value_share_pct"].max()
    worth = tables["discounted"]["present_value"]
    left = tables["pricing"].at[bonds[0], "years_to_maturity"]
    return {
        # Portfolio, with shares rounded to half a percent
        "paid_total": show(paid["total"], ",.0f"),
        "paid_principal": show(paid["principal"], ",.0f"),
        "paid_coupons": show(paid["coupon"], ",.0f"),
        "share_from": f"{round(2 * smallest) / 2:g}",
        "share_to": f"{round(2 * largest) / 2:g}",
        "second_longest": bonds[-2],
        "two_longest_share": show(held["dv01_share_pct"].iloc[-2:].sum(), ".0f"),
        # Yield curve
        "last_year_capital": in_words(worth.index[-1]).capitalize(),
        "last_worth": show(worth.iloc[-1], ",.0f"),
        "average_limit": show(curve.AVERAGE_LIMIT_BP, ""),
        "dip_year": in_words(int(facts["year of the dip"])),
        # Scenarios: errors of the quick formula, the first one rounded up to the next ten
        "formula_error": show(10 * math.ceil(formula_error(tables) / 10), ","),
        "shape_error": show(shape_errors(tables)[1], ","),
        "not_quoted": in_words(int(facts["bonds not quoted in March 2026"])),
        # One-year return
        "months_left": in_words(round(12 * (left - 1))),
    }


def later_texts(tables):
    """The same for the tabs Risk, Bonds vs stocks and Checks."""
    periods, dates = tables["var_periods"], tables["summary"]["date"]
    near, far = periods.loc[[MONTHLY[1]]], periods.loc[[FAR[1]]]
    year, in_year, others = worst_weeks_in_two_parts(tables)
    return {
        # Risk
        "bad_periods": in_words(len(near)).capitalize(),
        "far_periods": f"{in_words(len(far))} period{'' if len(far) == 1 else 's'}",
        "far_year": far["last_end"].iloc[-1][:4],
        "worst_months_year": worst_months_by_year(tables).idxmax(),
        "worst_month": period(dates["worst month, first day"], dates["worst month, last day"]),
        # Bonds vs stocks
        "many_gains": show(equity.MANY_GAINS, ""),
        "worst_weeks_year": year,
        "weeks_in_year": in_words(len(in_year)).capitalize(),
        "gained_in_year": in_words((in_year > 0).sum()),
        "other_weeks": in_words(len(others)),
        # Checks
        "fixing_rounding": show(summary.FIXING_ROUNDING_BP, ""),
        "largest_limit": show(curve.LARGEST_LIMIT_BP, ""),
        "one_end_error": show(shape_errors(tables)[0].max(), ",.0f"),
        "tests": f"{TESTS}+",
    }


# --- What happened in March 2026 and in 2022 -----------------------------------------------------

# These facts are not in our CSV files. Sources, checked on 25 December 2026:
#
# * The war in Iran pushed up oil prices, and expected inflation rose: Pekao TFI, market commentary
#   on March 2026 for the fund Pekao Obligacji Plus, 17 April 2026,
#   https://pekaotfi.pl/uploads/media/default/0001/26/951d8a94a322aa3aa3a853cfa2e0af6f29c93f41.pdf
# * The central bank cut its reference rate from 4% to 3.75%: Narodowy Bank Polski (NBP), press
#   release of 4 March 2026, https://nbp.pl/en/mpc-04-03-2026/
# * Inflation in Poland was 17.9% in October 2022: Statistics Poland (GUS), consumer price indices
#   in October 2022, https://stat.gov.pl/obszary-tematyczne/ceny-handel/wskazniki-cen/
#   wskazniki-cen-towarow-i-uslug-konsumpcyjnych-w-pazdzierniku-2022-roku,2,132.html
# * The central bank raised its reference rate to 6.75%: NBP, press release of 7 September 2022,
#   https://nbp.pl/en/press-release-from-the-meeting-of-the-monetary-policy-council-held-on-
#   7-september-2022
MARCH_EVENTS = "The war in Iran had pushed up oil prices, and investors feared higher inflation."
MARCH_BACKGROUND = (
    "The war in Iran pushed up oil prices, and investors feared higher inflation. Polish yields "
    "rose even though the central bank cut its rate that month."
)
YEAR_EVENTS = (
    "In 2022 inflation in Poland passed 17%, and the central bank raised its main rate to 6.75%."
)
MARCH_DAYS = ("2026-02-27", "2026-03-31")  # the last trading days of February and of March


def event_texts(tables):
    """Sentences about events outside our data, or empty texts when the data show another time.

    March 2026: the replayed move is from exactly that month, and Polish yields rose in it.
    2022: most of the results beyond the monthly VaR 95% ended in that year.
    """
    rise = tables["spread"].at[MARCH, "polish_change_bp"]
    march = scenarios.MARCH_2026 == MARCH_DAYS and rise > 0
    year = worst_months_by_year(tables).idxmax() == "2022"
    return {
        "march_events": MARCH_EVENTS if march else "",
        "march_background": MARCH_BACKGROUND if march else "",
        "year_events": YEAR_EVENTS if year else "",
    }


# --- The slider ----------------------------------------------------------------------------------


def slider_steps(tables, portfolio):
    """Everything that changes with the slider, keyed by its position: 4 is +1 pp, -12 is -3 pp.

    texts: for the places marked with data-show,
    widths: of the bars on Overview in percent of the longest one,
    places: how far the hill moves and where the markers on the charts stand, as variables for the
    stylesheet,
    tone: colour of Overview (loss, gain or none).

    Overview stops at ``REACH``, so beyond it only the other tabs change.
    """
    steps = {}
    for shift in tables["returns_grid"].index:
        overview = overview_step(tables, portfolio, max(-REACH, min(shift, REACH)))
        others = chart_step(tables, shift)
        steps[round(4 * shift)] = overview | {
            "texts": overview["texts"] | others["texts"],
            "places": overview["places"] | others["places"],
        }
    return steps


def move_of_yields(shift):
    """The end of the sentence "If yields...": rise by 0.5 percentage points."""
    if shift == 0:
        return "don’t move"
    points = f"{abs(shift):g} percentage point{'' if abs(shift) == 1 else 's'}"
    return f"{'rise' if shift > 0 else 'fall'} by {points}"


def overview_step(tables, portfolio, shift):
    """Overview at one position of the slider.

    In the strip the second number is the difference of the two rounded ones, so the sum on the
    page is always right.
    """
    rates = tables["curve_yearly"]["spot_pct"].to_dict()
    grid = tables["scenarios_grid"].loc[-REACH:REACH]
    longest_bar = grid.drop(index=WHOLE, level="series")["change"].abs().max()
    rows = grid.loc[shift]
    total, by_duration = round(rows.at[WHOLE, "change"]), round(rows.at[WHOLE, "from_duration"])
    if shift == 0:
        tone, title, outcome = "none", "No change on any bond", "keeps its value"
    else:
        tone = "loss" if total < 0 else "gain"
        title = f"The longer the bond, the larger the {tone}"
        outcome = f"{'loses' if total < 0 else 'gains'} PLN {show(abs(total), ',')}"
    texts = {
        "move": move_of_yields(shift), "outcome": outcome, "title": title,
        "shift": f"{show(shift, '+.2f')} pp", "total": show(total, "+,"),
        "by_duration": show(by_duration, "+,"), "rest": show(total - by_duration, ","),
    }
    for year in charts.marked_years(rates):
        texts[f"hill_{year}"] = f"{show(rates[year] + shift, '.2f')}%"
    widths = {}
    for series in by_maturity(portfolio):
        change, share = rows.loc[series, ["change", "change_pct"]]
        texts[f"{series}_change"] = show(change, "+,.0f")
        texts[f"{series}_pct"] = f"{show(share, '+.1f')}%"
        widths[series] = f"{charts.place(100 * abs(change) / longest_bar)}%"
    lift = f"{charts.place(-shift * charts.hill_scale(rates, REACH))}px"
    return {"texts": texts, "widths": widths, "places": {"--lift": lift}, "tone": tone}


def chart_step(tables, shift):
    """Scenarios and One-year return at one position of the slider.

    Names with wide are on Scenarios, or on both tabs, and names with year on One-year return. As
    on Overview, the rest is the difference of the two rounded numbers next to it.
    """
    whole = tables["scenarios_grid"].xs(WHOLE, level="series")
    year = tables["returns_grid"]
    total, by_duration = round(whole.at[shift, "change"]), round(whole.at[shift, "from_duration"])
    result = round(year.at[shift, "result"])
    outcome = f"{'earn' if result > 0 else 'lose'} PLN {show(abs(result), ',')}"
    texts = {
        "wide_shift": f"{show(shift, '+.2f')} pp",
        "wide_total": show(total, "+,"),
        "wide_by_duration": show(by_duration, "+,"),
        "wide_rest": show(total - by_duration, "+,"),
        "wide_pct": f"{show(whole.at[shift, 'change_pct'], '+.2f')}%",
        "year_move": move_of_yields(shift),
        "year_outcome": f"still {outcome}" if shift > 0 and result > 0 else outcome,
        "year_total": show(result, "+,"),
        "year_change": show(year.at[shift, "yield_change"], "+,.0f"),
    }
    zero_shift = tables["summary"].at["shift with a zero one-year result", "number"]
    places = tabs.marker(shift)
    places |= tabs.change_marker(shift, whole["change"].to_dict(), whole["from_duration"].to_dict())
    places |= tabs.year_marker(shift, year["result"].to_dict(), zero_shift)
    return {"texts": texts, "places": places}
