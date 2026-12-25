"""Texts of the dashboard: the slider by hand, and sentences that must be true for the data."""

import pandas as pd
import pytest

from bondrisk import dashboard, scenarios, texts
from page_reader import Page


# --- The slider ----------------------------------------------------------------------------------


@pytest.fixture
def steps():
    """Five positions of the slider for two bonds. The longer bond is first in the file."""
    portfolio = pd.DataFrame({
        "series": ["LONG", "SHORT"], "maturity": pd.to_datetime(["2035-01-25", "2028-01-25"]),
    })
    grid = pd.DataFrame([
        (-0.25, "LONG", 30.4, 0.76, None), (-0.25, "SHORT", 10.4, 0.26, None),
        (-0.25, "PORTFOLIO", 40.8, 0.51, 40.4),
        (0.0, "LONG", 0.0, 0.0, None), (0.0, "SHORT", 0.0, 0.0, None),
        (0.0, "PORTFOLIO", 0.0, 0.0, 0.0),
        (1.0, "LONG", -120.6, -3.02, None), (1.0, "SHORT", -40.0, -1.0, None),
        (1.0, "PORTFOLIO", -160.6, -2.01, -170.4),
        (2.0, "LONG", -241.2, -6.03, None), (2.0, "SHORT", -69.0, -1.73, None),
        (2.0, "PORTFOLIO", -310.2, -3.88, -340.8),
        (3.0, "LONG", -350.0, -8.75, None), (3.0, "SHORT", -105.3, -2.63, None),
        (3.0, "PORTFOLIO", -455.3, -5.69, -511.2),
    ], columns=["shift_pp", "series", "change", "change_pct", "from_duration"])
    curve = pd.DataFrame({"spot_pct": [4.0, 5.0, 6.0]}, index=[1, 2, 3])
    year = pd.DataFrame({
        "shift_pp": [-0.25, 0.0, 1.0, 2.0, 3.0],
        "yield_change": [100.2, 0.0, -300.4, -610.4, -962.0],
        "result": [500.0, 400.0, 100.0, -210.4, -562.0],
    })
    facts = pd.DataFrame({"number": [1.5]}, index=["shift with a zero one-year result"])
    tables = {
        "scenarios_grid": grid.set_index(["shift_pp", "series"]), "curve_yearly": curve,
        "returns_grid": year.set_index("shift_pp"), "summary": facts,
    }
    return texts.slider_steps(tables, portfolio)


def test_rise_in_yields(steps):
    assert list(steps) == [-1, 0, 4, 8, 12]  # one position is 0.25 pp
    assert steps[4] == {
        "texts": {
            "move": "rise by 1 percentage point", "outcome": "loses PLN 161",
            "title": "The longer the bond, the larger the loss", "shift": "+1.00 pp",
            # The rest is the difference of the rounded numbers, so the page adds up.
            "total": "−161", "by_duration": "−170", "rest": "9",
            "hill_1": "5.00%", "hill_3": "7.00%",
            "SHORT_change": "−40", "SHORT_pct": "−1.0%",
            "LONG_change": "−121", "LONG_pct": "−3.0%",
            # Scenarios and One-year return
            "wide_shift": "+1.00 pp", "wide_total": "−161", "wide_by_duration": "−170",
            "wide_rest": "+9", "wide_pct": "−2.01%",
            "year_move": "rise by 1 percentage point", "year_outcome": "still earn PLN 100",
            "year_total": "+100", "year_change": "−300",
        },
        "widths": {"SHORT": "16.6%", "LONG": "50%"},  # of the longest bar on Overview, 241.2
        "places": {
            "--lift": "-27.1px",  # up, 216.8 pixels for the highest rate with a shift of 2 pp, 8%
            "--at": "66.67%", "--pull": "-50%",  # 4 of the 6 pp between the ends of the axis
            # 305.2 pixels from 40.8 to -511.2, so the zero is at 44.8 and the dot 88.8 lower
            "--dot": "133.6px", "--box": "14px", "--captions": "1",
            # 0.25 pixels for PLN 1 and the zero at 210. The marker starts at 40, the bar has 25.
            "--stem": "145px", "--zero": "0",  # the zero, at +1.5 pp, is too close to the marker
        },
        "tone": "loss",
    }


def test_fall_in_yields(steps):
    shown, places = steps[-1]["texts"], steps[-1]["places"]
    assert shown["move"] == shown["year_move"] == "fall by 0.25 percentage points"
    assert shown["outcome"] == "gains PLN 41"
    assert shown["title"] == "The longer the bond, the larger the gain"
    assert (shown["shift"], shown["hill_1"]) == ("−0.25 pp", "3.75%")
    assert (shown["by_duration"], shown["rest"], shown["total"]) == ("+40", "1", "+41")
    assert (steps[-1]["tone"], places["--lift"]) == ("gain", "6.8px")
    assert (shown["wide_rest"], shown["wide_pct"]) == ("+1", "+0.51%")
    assert (shown["year_outcome"], shown["year_change"]) == ("earn PLN 500", "+100")
    assert (places["--at"], places["--stem"], places["--zero"]) == ("45.83%", "45px", "1")
    assert (places["--dot"], places["--box"]) == ("22.2px", "48.2px")  # the box is under the line


def test_no_change(steps):
    shown, places = steps[0]["texts"], steps[0]["places"]
    assert (shown["move"], shown["outcome"]) == ("don’t move", "keeps its value")
    assert shown["title"] == "No change on any bond"
    assert (shown["shift"], shown["total"], shown["LONG_pct"]) == ("0.00 pp", "0", "0.0%")
    assert (steps[0]["tone"], places["--lift"]) == ("none", "0px")
    assert set(steps[0]["widths"].values()) == {"0%"}
    assert (shown["wide_total"], shown["wide_rest"], shown["wide_pct"]) == ("0", "0", "0.00%")
    assert (shown["year_move"], shown["year_outcome"]) == ("don’t move", "earn PLN 400")
    assert (shown["year_total"], shown["year_change"]) == ("+400", "0")
    assert (places["--at"], places["--stem"]) == ("50.00%", "70px")


def test_overview_stops_at_two_percentage_points(steps):
    def overview(position):
        step = steps[position]
        shown = {
            name: text for name, text in step["texts"].items()
            if not name.startswith(("wide", "year"))
        }
        return shown, step["widths"], step["places"]["--lift"], step["tone"]

    assert overview(12) == overview(8)
    assert overview(8)[0]["move"] == "rise by 2 percentage points"
    assert overview(8)[2] == "-54.2px"
    shown, places = steps[12]["texts"], steps[12]["places"]
    assert shown["year_move"] == "rise by 3 percentage points"
    assert (shown["wide_shift"], shown["wide_total"]) == ("+3.00 pp", "−455")
    assert (shown["year_outcome"], shown["year_total"]) == ("lose PLN 562", "−562")
    assert (places["--at"], places["--pull"]) == ("100.00%", "calc(-100% + 8px)")
    # For a loss the marker ends on the zero line, and the bar goes down from there.
    assert places["--stem"] == steps[8]["places"]["--stem"] == "170px"


def test_panel_shows_the_same_difference_as_the_strip(first):
    """-160.6 and -170.4 differ by 9.8, but the page shows -161 and -170, so the rest is 9."""
    tables = first.tables | {"scenarios_grid": first.tables["scenarios_grid"].copy()}
    row = (1.0, "PORTFOLIO")
    tables["scenarios_grid"].loc[row, ["change", "from_duration"]] = [-160.6, -170.4]
    assert texts.slider_steps(tables, first.portfolio)[4]["texts"]["rest"] == "9"
    assert texts.other_texts(tables, first.portfolio)["up_rest"] == "9"


# --- True and false sentences --------------------------------------------------------------------

LONGEST, WHOLE = "DS0436", "PORTFOLIO"  # in the first set of invented data

# Every sentence with a change in the data that makes it false and leaves all others true: table,
# row, column, new value. Two cells change together where one would spoil another sentence too.
FALSE = [
    ("I hold the same number of each bond", "portfolio", 0, "quantity", 7),
    ("all payments come in the next ten years", "pricing", LONGEST, "years_to_maturity", 10.2),
    ("the longer the bond, the larger the loss or the gain",
     "scenarios_grid", (-0.25, LONGEST), "change", 1.0),
    ("the longer the bond, the larger the loss or the gain",
     "scenarios_grid", (3.0, LONGEST), "change_pct", -0.1),
    ("the longer I wait for the money, the higher the duration",
     "risk", LONGEST, "modified_duration", 1.5),
    ("duration makes losses look bigger and gains smaller",
     "scenarios_grid", (-2.5, WHOLE), "from_duration", 1e6),
    ("convexity explains a part of the difference",  # 724.9
     "scenarios_grid", (1.0, WHOLE), "from_convexity", 730.0),
    ("the longest bond carries more of the risk than of the value",
     "risk", ["DS1033", LONGEST], "value_share_pct", [2.0, 31.0]),
    ("the longest bond costs less than its face value, another one more",
     "pricing", LONGEST, "clean_price", 1000.5),
    ("the longest bond costs less than its face value, another one more",
     "pricing", slice(None), "clean_price", 990.0),
    ("the longest bond has the smallest break-even",
     "break_even", LONGEST, "full_break_even_pp", 9.0),
    ("lending for longer pays more", "curve_yearly", 5, "spot_pct", 1.0),
    ("only the last payment of the longest bond has no rate yet",
     "summary", "point before the longest bond", "number", 5.0),
    ("a repeat of March 2026 would cost money", "scenarios", "March 2026", "change", 10.0),
    ("in March 2026 both yields rose and the spread widened",
     "spread", texts.MARCH, "spread_change_bp", -3.0),
    ("coupons, pull to par and roll-down are all gains",
     "returns", "curve unchanged", "roll_down", -1.0),
    ("my history and the weeks with WIG20 start in the same year",
     "summary", "first day of the history", "date", "2020-12-30"),
    ("only some years stand out", "equity_correlation", slice(None), "relation", "positive"),
    ("only some years stand out",
     "equity_correlation", "2022", "relation", texts.BY_CHANCE),  # leaves only 2023
    ("the daily VaR failed at least once in every year",
     "backtest_years", ("main", "2022"), "exceedances", 0),
    ("I can't say these bonds protect you when stocks fall",
     "equity_summary", texts.WORST_WEEKS, "answer", "usually protects"),
    ("in the real month the portfolio earned money", "explain", "actual result", "amount", -5.0),
    ("no coupon was paid in the real month", "explain_bonds", WHOLE, "cash_coupon", 575.0),
    # Portfolio and Yield curve
    ("at most one bond repays in a year", "portfolio", 0, "maturity", pd.Timestamp("2029-01-25")),
    ("the two longest bonds are a third of the money and over half of the risk",
     "risk", "DS1033", "value_share_pct", 22.0),
    ("the two longest bonds are a third of the money and over half of the risk",
     "risk", "DS1033", "dv01_share_pct", 19.0),
    ("the forward rate dips in one year, and on a smooth curve it doesn't",
     "curve_yearly", 8, "forward_pct", 7.2),
    ("the forward rate dips in one year, and on a smooth curve it doesn't",
     "curve_yearly", 9, "forward_pct", 7.0),
    ("the forward rate dips in one year, and on a smooth curve it doesn't",
     "summary", "reference curve in the year of the dip", "number", -0.01),
    ("the average difference from an independent curve is within my limit",
     "summary", "average difference from the reference curve", "number", 5.1),
    # Scenarios
    ("a fall in yields helps me more than a rise hurts",
     "scenarios_grid", (2.5, WHOLE), ["change", "from_duration"], [-1e6, -2e6]),
    ("the difference between the gain and the loss comes from convexity",
     "scenarios_grid", (-1.0, WHOLE), "from_convexity", 760.0),  # 1,438.5 instead of 1,349.3
    ("the gap between the dashed line and the edge of the colour is mostly convexity",
     "scenarios_grid", (3.0, WHOLE), "from_convexity", 2000.0),
    ("the quick formula is off by about the same amount for both ends of the curve",
     "scenarios", texts.STEEPER, "error", -1300.0),
    ("the quick formula misses much more when the curve changes shape",
     "scenarios", [texts.STEEPER, texts.FLATTER], "error", [-200.0, 200.0]),
    ("steepening and flattening cost money", "scenarios", texts.FLATTER, "change", 5.0),
    ("in March 2026 Polish yields rose much more than German ones",
     "spread", texts.MARCH, "bund_change_bp", 50.0),
    ("some of my bonds weren't quoted in March 2026",
     "summary", "bonds not quoted in March 2026", "number", 1),
    ("some of my bonds weren't quoted in March 2026",
     "summary", "bonds not quoted in March 2026", "number", 6),
    # One-year return
    ("the longest bond pays the highest yield", "break_even", "DS1033", "ytm_pct", 6.5),
    ("only the shortest bond has so little time left that its bar is cut",
     "break_even", "WS0429", "short_maturity", True),
    ("only the shortest bond has so little time left that its bar is cut",
     "break_even", "WS0428", "short_maturity", False),
    ("after a year every bond rolls down to a lower yield",
     "returns_bonds", (texts.NO_MOVE, "PS0130"), "roll_down", -1.0),
    ("most of the one-year result is coupons", "returns", texts.NO_MOVE, "result", 60000.0),
    ("roll-down explains why the chart crosses zero after the break-even",
     "summary", "room from roll-down", "number", 0.2),
    ("I still earn money at +2 pp, and the chart crosses zero before its end",
     "returns_grid", 2.0, "result", -5.0),
    ("I still earn money at +2 pp, and the chart crosses zero before its end",
     "returns_grid", 3.0, "result", 5.0),
    # Risk. In the first set 48 of 75 bad results and 28 of 76 failures are from 2023.
    ("most of the results beyond the VaR 95% come from one year",
     "var_periods", 95, "windows", [5, 20, 12, 2, 1, 28, 7]),
    ("the daily VaR failed about as often as it should",
     "backtest_years", ("main", "all days"), "exceedances", 82),  # 66 expected, 15.8 allowed
    ("the daily VaR failed about as often as it should",
     "backtest_years", ("main", "all days"), "exceedances", 50),
    ("the daily VaR didn't fail evenly", "backtest_years", ("main", "2023"), "exceedances", 19),
    ("the daily VaR didn't fail evenly", "backtest_years", ("main", "2024"), "exceedances", 7),
    # Bonds vs stocks
    ("the correlation of the whole history is above what could be chance",
     "equity_correlation", "all weeks", "relation", texts.BY_CHANCE),
    ("most of the correlation comes from one year, and without it it's as good as zero",
     "summary", "correlation without this year", "number", 0.125),  # the band is 0.123
    ("most of the correlation comes from one year, and without it it's as good as zero",
     "equity_correlation", "all weeks", "correlation", 0.17),  # without the year 0.09
    ("in the worst weeks for stocks my bonds changed by almost nothing on average",
     "equity_summary", texts.WORST_WEEKS, "mean_portfolio_pct", -0.11),
    ("most of the worst weeks were in one year, and my bonds mostly lost in them",
     "equity_worst", 7, "portfolio_pct", 0.3),  # a third gain in the six weeks of 2023
    ("most of the worst weeks were in one year, and my bonds mostly lost in them",
     "equity_worst", [8, 9], "date", ["2022-11-18", "2022-12-09"]),  # leaves four weeks in 2023
    ("in the other worst weeks my bonds gained every time",
     "equity_worst", 0, "portfolio_pct", -0.3),
    ("in the years that stand out bonds and stocks moved together",
     "equity_correlation", "2025", "relation", "negative"),
    # Checks
    ("the yields of all my bonds fell in the real month",
     "explain_bonds", "WS0428", "yield_change", -1.0),
    ("my yields differ from the fixing only by its rounding",
     "summary", "largest difference from the fixing", "number", 0.51),
    ("the largest difference from an independent curve is within my limit",
     "summary", "largest difference from the reference curve", "number", 15.1),
    ("the unexplained part is within its limit", "explain", "unexplained", "amount", -468.0),
    ("the curve ends with my longest bond", "summary", "last point of the curve", "number", 9.4),
]
# In the first set there is only one period beyond the VaR 99%, and in the second set three.
FALSE_IN_SECOND = [
    ("the results beyond the VaR 99% all come from one year",
     "var_periods", 99, "last_end", ["2023-12-29", "2024-05-10", "2024-10-18"]),
]


def test_every_sentence_has_a_case(first, second):
    for page in (first, second):
        claims = texts.claims(page.tables, page.portfolio)
        assert all(claims.values())
        assert claims.keys() == {sentence for sentence, *_ in FALSE + FALSE_IN_SECOND}


def build_stops(page, sentence, table, row, column, value):
    """Change the data and check that the page is not built because of this one sentence."""
    tables = {name: frame.copy() for name, frame in page.tables.items()}
    portfolio = page.portfolio.copy()
    (tables | {"portfolio": portfolio})[table].loc[row, column] = value
    with pytest.raises(ValueError) as problem:
        dashboard.build(tables, portfolio)
    assert str(problem.value).endswith(f"change the text of the page: {[sentence]}")


CASE = ("sentence", "table", "row", "column", "value")


@pytest.mark.parametrize(CASE, FALSE, ids=[case[0] for case in FALSE])
def test_page_stops_and_names_the_false_sentence(first, sentence, table, row, column, value):
    build_stops(first, sentence, table, row, column, value)


@pytest.mark.parametrize(CASE, FALSE_IN_SECOND, ids=[case[0] for case in FALSE_IN_SECOND])
def test_page_from_the_second_set_stops_too(second, sentence, table, row, column, value):
    build_stops(second, sentence, table, row, column, value)


# --- Sentences about events outside our data -----------------------------------------------------


def places(html, sentence):
    """Tabs with this sentence, also where it is only a part of a longer text."""
    return [
        next(name for name in names if name.startswith("tab-"))
        for names, text in Page(html).texts if sentence in text
    ]


def with_worst_months_from(page, year):
    """Tables of the first set, where most of the worst months are from 2023, moved to ``year``."""
    periods = page.tables["var_periods"].copy()
    for column in ("first_end", "last_end"):
        periods[column] = periods[column].str.replace("2023", year)
    return page.tables | {"var_periods": periods}


def test_year_2022_is_explained_only_when_the_worst_months_are_from_2022(first, second):
    assert places(first.html, "inflation in Poland passed") == []
    assert places(second.html, "inflation in Poland passed") == []
    for year, expected in (("2022", ["tab-risk"]), ("2024", [])):
        html = dashboard.build(with_worst_months_from(first, year), first.portfolio)
        assert places(html, f"most of them come from {year}.") == ["tab-risk"]
        assert places(html, texts.YEAR_EVENTS) == expected


def test_march_2026_is_explained_only_for_the_move_from_that_month(first, monkeypatch):
    assert places(first.html, texts.MARCH_EVENTS) == ["tab-overview"]
    assert places(first.html, texts.MARCH_BACKGROUND) == ["tab-scenarios"]
    for days in (("2026-03-31", "2026-04-30"), ("2026-02-27", "2026-04-30")):
        monkeypatch.setattr(scenarios, "MARCH_2026", days)
        html = dashboard.build(first.tables, first.portfolio)
        assert places(html, "Iran") == places(html, "central bank cut") == []


def test_march_2026_is_not_explained_when_polish_yields_fell(first):
    spread = first.tables["spread"].copy()
    spread.loc[texts.MARCH, "polish_change_bp"] = -5.0
    shown = texts.event_texts(first.tables | {"spread": spread})
    assert (shown["march_events"], shown["march_background"]) == ("", "")
