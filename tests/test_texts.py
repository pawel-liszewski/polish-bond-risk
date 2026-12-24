"""Texts of the dashboard: the slider by hand, and sentences that must be true for the data."""

import pandas as pd
import pytest

from bondrisk import dashboard, texts


# --- The slider ----------------------------------------------------------------------------------


@pytest.fixture
def steps():
    """Three positions of the slider for two bonds. The longer bond is first in the file."""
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
    ], columns=["shift_pp", "series", "change", "change_pct", "from_duration"])
    curve = pd.DataFrame({"spot_pct": [4.0, 5.0, 6.0]}, index=[1, 2, 3])
    tables = {"scenarios_grid": grid.set_index(["shift_pp", "series"]), "curve_yearly": curve}
    return texts.slider_steps(tables, portfolio)


def test_rise_in_yields(steps):
    assert list(steps) == [-1, 0, 4]  # one position is 0.25 pp
    assert steps[4] == {
        "texts": {
            "move": "rise by 1 percentage point", "outcome": "loses PLN\u00a0161",
            "title": "The longer the bond, the larger the loss", "shift": "+1.00 pp",
            # The rest is the difference of the rounded numbers, so the page adds up.
            "total": "−161", "by_duration": "−170", "rest": "9",
            "hill_1": "5.00%", "hill_3": "7.00%",
            "SHORT_change": "−40", "SHORT_pct": "−1.0%",
            "LONG_change": "−121", "LONG_pct": "−3.0%",
        },
        "widths": {"SHORT": "33.2%", "LONG": "100%"},  # of the longest bar in all positions
        "lift": "-27.1px",  # up, 216.8 pixels for the highest rate with the largest shift, 6 + 2 pp
        "tone": "loss",
    }


def test_fall_in_yields(steps):
    shown = steps[-1]["texts"]
    assert shown["move"] == "fall by 0.25 percentage points"
    assert shown["outcome"] == "gains PLN\u00a041"
    assert shown["title"] == "The longer the bond, the larger the gain"
    assert (shown["shift"], shown["hill_1"]) == ("−0.25 pp", "3.75%")
    assert (shown["by_duration"], shown["rest"], shown["total"]) == ("+40", "1", "+41")
    assert (steps[-1]["tone"], steps[-1]["lift"]) == ("gain", "6.8px")


def test_no_change(steps):
    shown = steps[0]["texts"]
    assert (shown["move"], shown["outcome"]) == ("don’t move", "keeps its value")
    assert shown["title"] == "No change on any bond"
    assert (shown["shift"], shown["total"], shown["LONG_pct"]) == ("0.00 pp", "0", "0.0%")
    assert (steps[0]["tone"], steps[0]["lift"]) == ("none", "0px")
    assert set(steps[0]["widths"].values()) == {"0%"}


def test_panel_shows_the_same_difference_as_the_strip(first):
    """-160.6 and -170.4 differ by 9.8, but the page shows -161 and -170, so the rest is 9."""
    tables = first.tables | {"scenarios_grid": first.tables["scenarios_grid"].copy()}
    row = (1.0, "PORTFOLIO")
    tables["scenarios_grid"].loc[row, ["change", "from_duration"]] = [-160.6, -170.4]
    assert texts.slider_steps(tables, first.portfolio)[4]["texts"]["rest"] == "9"
    assert texts.other_texts(tables, first.portfolio)["up_rest"] == "9"


# --- True and false sentences --------------------------------------------------------------------

LONGEST, WHOLE = "DS0436", "PORTFOLIO"  # in the first set of invented data

# Every sentence with one change in the data that makes it false: table, row, column, new value.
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
     "scenarios_grid", (-2.0, WHOLE), "from_duration", 1e6),
    ("convexity explains a part of the difference",
     "scenarios_grid", (1.0, WHOLE), "from_convexity", 1e6),
    ("the longest bond carries more of the risk than of the value",
     "risk", LONGEST, "value_share_pct", 90.0),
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
     "equity_correlation", ["2024", "2027"], "relation", texts.BY_CHANCE),  # leaves only 2022
    ("the daily VaR failed at least once in every year",
     "backtest_years", ("main", "2023"), "exceedances", 0),
    ("I can't say these bonds protect you when stocks fall",
     "equity_summary", texts.WORST_WEEKS, "answer", "usually protects"),
    ("in the real month the portfolio earned money", "explain", "actual result", "amount", -5.0),
    ("no coupon was paid in the real month", "explain_bonds", WHOLE, "cash_coupon", 575.0),
]


def test_every_sentence_has_a_case(first, second):
    for page in (first, second):
        claims = texts.claims(page.tables, page.portfolio)
        assert all(claims.values())
        assert claims.keys() == {sentence for sentence, *_ in FALSE}


@pytest.mark.parametrize(
    ("sentence", "table", "row", "column", "value"), FALSE, ids=[case[0] for case in FALSE],
)
def test_page_stops_and_names_the_false_sentence(first, sentence, table, row, column, value):
    tables = {name: frame.copy() for name, frame in first.tables.items()}
    portfolio = first.portfolio.copy()
    (tables | {"portfolio": portfolio})[table].loc[row, column] = value
    with pytest.raises(ValueError) as problem:
        dashboard.build(tables, portfolio)
    assert str(problem.value).endswith(f"change the text of the page: {[sentence]}")
