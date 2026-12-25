"""All tabs except Overview.

First the charts, on numbers small enough to check by hand. Then the finished pages: every sentence
and every cell with a result is written here once more, from other tables than the page uses
wherever that is possible.
"""

import math
import re

import numpy as np
import pandas as pd
import pytest

from bondrisk import pricing, tabs, words
from test_charts import colors, values
from test_dashboard import MONTH, WHOLE, by_maturity, html_of, number, numbers

LAST_SCENARIOS = ["bear steepening", "bear flattening"]


def paths(drawn):
    return re.findall(r' d="([^"]+)"', drawn)


# --- Charts, by hand -----------------------------------------------------------------------------


def test_row_and_bar():
    columns = ['class="hp"', 'data-term="ytm"']
    assert tabs.row(columns, "SHORT", ["1", "2"]) == (
        '<tr><th scope="row">SHORT</th><td class="hp">1</td><td data-term="ytm">2</td></tr>'
    )
    assert tabs.row(columns, "LONG", ["1", "2"], longest=True).startswith('<tr class="longest">')
    with pytest.raises(ValueError):  # a cell is missing
        tabs.row(columns, "SHORT", ["1"])
    assert tabs.bar(33.333, "7", "loss") == (
        '<div class="bc loss"><div class="hp"><div style="width: 33.3%"></div></div>'
        "<div>7</div></div>"
    )


def test_yearly_payments():
    drawn = tabs.yearly_payments([(2027, 600.0, 0.0, ""), (2028, 1300.0, 10000.0, "AB0128")])
    assert values(drawn, "height") == [12, 0, 26, 200]  # 226 pixels for 11,300, so 2 for 100
    assert re.findall(r">([^<]+)<", drawn) == ["600", "1", "11,300", "11", "AB0128"]
    assert 'aria-label="Payments by year, in PLN: 2027 600, 2028 11,300."' in drawn
    assert re.findall(r">([^<]+)<", tabs.year_names([2027, 2108])) == [
        "2027", "’27", "2108", "’08",
    ]


def test_share_bar():
    drawn = tabs.share_bar("Share of the risk", {"SHORT": 8.04, "LONG": 91.96}, with_names=False)
    assert values(drawn, "flex") == [8, 92]
    assert 'aria-label="Share of the risk: SHORT 8.0%, LONG 92.0%."' in drawn
    # On phones 8% of the bar is too narrow for a number.
    assert '<div class="hp">8.0%</div>' in drawn and "<div>92.0%</div>" in drawn
    assert "SHORT</div>" in tabs.share_bar("Share of the value", {"SHORT": 100.0}, with_names=True)


def test_curve_hill():
    # 309.55 pixels for the highest forward rate, 6.191%, so 50 for 1 pp. The bottom is at 336.
    drawn = tabs.curve_hill({1: 4.0, 2: 5.0, 3: 5.0}, {2: 6.191, 3: 5.0})
    steps, line, hill = paths(drawn)
    assert line == "M100 136 V26.4 H200 V86 H300"
    assert steps == f"{line} V336 H100 Z"
    assert hill == "M-2400 136 L100 136 L200 86 L300 86 L2700 86 V700 H-2400 Z"
    tops = values(drawn, "top")
    assert tops[:6] == [152, 136, 102, 86, 102, 86]  # every rate is written 16 pixels lower
    assert tops[6:] == [2.4, 62]  # and every forward rate 24 pixels above its step
    assert values(drawn, "left") == [33.3, 33.3, 66.7, 66.7, 100, 100, 33.3, 66.7]
    assert re.findall(r'class="(spot[^"]*)"', drawn) == ["spot", "spot beside mid", "spot last"]
    assert "from 4.00% for one year to 5.00% for three years, with forward rates" in drawn


def test_captions_that_stay_on_phones():
    def on_phones(drawn):
        captions = re.findall(r'<div([^>]*)>([^<]+)</div>', drawn)
        return [text for attributes, text in captions if "mid" not in attributes]

    assert on_phones(tabs.curve_years(9)) == ["1 year", "3", "5", "7", "9 years"]
    assert on_phones(tabs.curve_years(8)) == ["1 year", "3", "5", "8 years"]  # 7 would touch 8
    rates = {year: float(year) for year in range(1, 10)}
    drawn = tabs.curve_hill(rates, {2: 9.0}).replace(' aria-hidden="true"', "")
    assert on_phones(drawn) == ["1.00%", "3.00%", "5.00%", "9.00%", "9.00"]


def test_change_chart():
    # From 80 to -72.6 there are 305.2 pixels, so 2 for PLN 1, and the zero is at 22.2 + 160.
    changes, by_duration = {-1: 80.0, 0: 0.0, 1: -60.0}, {-1: 72.6, 0: 0.0, 1: -72.6}
    drawn = tabs.change_chart(changes, by_duration)
    gain, loss, zero, dashed, line = paths(drawn)
    assert gain == "M800 182.2 L800 22.2 L1200 182.2 L1200 182.2 Z"  # 400 pixels for 1 pp
    assert loss == "M1200 182.2 L1200 182.2 L1600 302.2 L1600 182.2 Z"
    assert (zero, dashed) == ("M0 182.2 L2400 182.2", "M800 37 L1600 327.4")
    assert line == "M800 22.2 L1200 182.2 L1600 302.2"
    assert colors(drawn) == ["gain", "loss"]
    assert values(drawn, "top") == [150.2, 190.2, 212.2]  # the words around the line of zero
    assert "from −1 to +1 percentage points: from +80 to −60" in drawn
    assert tabs.change_marker(1, changes, by_duration) == {
        "--dot": "302.2px", "--box": "14px", "--captions": "1",
    }
    # For a fall the white box hangs over the captions on the left, so on narrow screens they hide.
    assert tabs.change_marker(-1, changes, by_duration)["--captions"] == "0"


def test_curve_move():
    drawn = tabs.curve_move([4.0, 5.0, 6.0], [4.0, 5.2, 7.0], 4.0, 7.0, "Steepening")
    area, before, after = paths(drawn)  # 80.1 pixels for 3 pp, from 106.2 up
    assert before == "M0 106.2 L400 79.5 L800 52.8"
    assert after == "M0 106.2 L400 74.2 L800 26.1"
    assert area == "M0 106.2 L400 74.2 L800 26.1 L800 52.8 L400 79.5 L0 106.2 Z"


def test_year_bars():
    # From 500 to -31 there are 265.5 pixels, so 0.5 for PLN 1, and the zero is at 85 + 250.
    results = {-1.0: 500.0, 0.0: 250.0, 0.5: 2.0, 1.0: -31.0}
    drawn = tabs.year_bars(results, zero_shift=0.52, start=1)
    bars = re.findall(r'<div class="([^"]+)" data-at="(-?\d+)" style="left: ([\d.]+)%', drawn)
    assert bars == [
        ("earned", "-4", "33.33"), ("earned", "0", "50.00"), ("earned", "2", "58.33"),
        ("lost now", "4", "66.67"),
    ]
    assert values(drawn, "height") == [250, 125, 2, 15.5]  # at least 2 pixels
    assert values(drawn, "top") == [85, 210, 333, 335, 334, 271, 247]  # bars, line, caption
    assert values(drawn, "left")[-2:] == [58.67, 58.67]  # 0.52 pp is 3.52 of the 6 pp on the axis
    assert "zero at about +0.5 pp" in drawn
    spoken = "Result after a year by the move of the curve: −1 pp +500, no move +250, +1 pp −31."
    assert f">{spoken}<" in drawn


def test_source_bar():
    drawn = tabs.source_bar(1200.0, 200.0, 600.0)
    assert values(drawn, "flex") == [60, 10, 30]
    assert 'aria-label="Coupons 1,200, pull to par 200, roll-down 600."' in drawn


def test_month_hill():
    # Ranges of 5,000 from -10,000 to 10,000 with 1, 2, 4 and 1 results: 67 pixels for one.
    results = [-9000.0, -3000.0, -1000.0, 0.0, 1.0, 2.0, 4999.0, 5001.0]
    counts, low = tabs.month_ranges(results)
    assert (counts.tolist(), low) == ([1, 2, 4, 1], -10000)
    drawn = tabs.month_hill(results, limit=2500.0, worst=2)
    black, red, dashed = paths(drawn)
    assert black == (
        "M-2400 286 H0 V219 H50 V152 H100 V18 H150 V219 H200 V286 H2600 V700 H-2400 Z"
    )
    assert red == "M0 286 V219 H50 V152 H75 V286 Z"  # up to VaR, in the middle of the second range
    assert dashed == "M75 70 L75 286"
    assert colors(drawn) == ["on", "loss"]
    assert values(drawn, "left") == [37.5]
    assert values(drawn, "width") == [30.2]  # the caption that ends before the line
    assert ">VaR 95%</button><br><strong>−2,500</strong>" in drawn
    assert "Red is the worst 5%, 2 of 8 results" in drawn
    assert "Distribution of 8 simulated monthly results" in drawn


def test_axis_of_the_months():
    axis = tabs.month_axis([-52000.0, 48000.0])  # from -55,000 to 50,000
    assert re.findall(r'<div([^>]*) style="left: ([\d.]+)%">([^<]+)<', axis) == [
        (' class="first"', "4.8", "−50"), ("", "28.6", "−25"), ("", "52.4", "0"),
        ("", "76.2", "+25"), (' class="last"', "100", "+50"),
    ]
    assert re.findall(r">([^<]+)<", tabs.month_axis([-9000.0, 26000.0])) == ["0", "+25"]


def test_failure_bars():
    years = [("2024", 14, 12.9), ("2025", 7, 7.5), ("2026", 6, 5.8)]
    drawn = tabs.failure_bars(years, 13, pd.Timestamp("2026-11-20"))
    assert values(drawn, "height") == [196, 98, 84]  # the worst year has 196 pixels
    assert values(drawn, "bottom") == [201, 103, 89, 182]  # numbers 5 pixels higher, 13 days
    assert colors(drawn, "background") == ["accent", "quiet", "accent"]  # 6 is more than 5.8
    assert re.findall(r">([^<\n]+)<", drawn) == [
        "14", "7", "6", "expected: about 13 a year", "2024", "2025", "2026 to Nov",
    ]
    assert "daily VaR: 2024 14, 2025 7, 2026 to Nov 6. I expected about 13 a year." in drawn


def test_period_bars():
    drawn = tabs.period_bars([("2022-06-14", "2022-06-21", 5), ("2022-10-07", "2022-11-04", 20)])
    assert values(drawn, "width") == [25, 100]
    assert re.findall(r">([^<]+)<", drawn) == ["June 2022", "5", "Oct to Nov 2022", "20"]


def test_rolling_hill():
    dates = pd.Series(pd.to_datetime(["2022-01-01", "2022-01-11", "2022-03-22", "2022-04-11"]))
    drawn = tabs.rolling_hill(dates, [0.1, 0.5, -0.2, 0.0], band=0.3)  # 270 pixels for 1
    hill, zero = paths(drawn)
    assert hill == "M0 196 L0 169 L60 61 L480 250 L600 196 L600 196 Z"  # 6 for every day
    assert zero == "M0 196 L600 196"
    # The band, the highest window, the lowest one and the caption inside the band
    assert values(drawn, "top") == [115, 31.7, 254.7, 252]
    assert values(drawn, "right") == [91.2, 17.5]
    assert values(drawn, "height") == [162]
    assert re.findall(r">([^<\n]+)<", drawn) == [
        "+0.50", "Jan 2022", "−0.20", " Mar 2022", "could be chance",
    ]
    assert "from January 2022 to April 2022" in drawn


def test_rolling_hill_shrinks_to_stay_on_the_drawing():
    dates = pd.Series(pd.to_datetime(["2022-01-01", "2022-01-11", "2022-01-21"]))
    above, _ = paths(tabs.rolling_hill(dates, [0.0, 0.95, 0.0], band=0.3))
    assert above == "M0 196 L0 196 L300 6 L600 196 L600 196 Z"  # 200 pixels for 1
    below, _ = paths(tabs.rolling_hill(dates, [0.0, -0.8, 0.0], band=0.3))
    assert below == "M0 196 L0 196 L300 276 L600 196 L600 196 Z"  # 100 pixels for 1


def test_years_under_the_rolling_correlation():
    dates = pd.Series(pd.to_datetime(["2022-05-22", "2022-09-01", "2023-07-31"]))  # 435 days
    drawn = tabs.rolling_years(dates)
    assert re.findall(r"left: ([\d.]+)%\">(\d+)<", drawn) == [("9.2", "2022"), ("93.1", "2023")]
    # A year without 1 July on the chart has no caption.
    dates = pd.Series(pd.to_datetime(["2022-07-02", "2023-06-30"]))
    assert tabs.rolling_years(dates) == ""


def test_result_stairs():
    # Levels 0, 200, 300, 250, 1000 and 1180, so the scale is 0.2 pixels for PLN 1.
    drawn = tabs.result_stairs([200.0, 100.0, -50.0, 750.0], 180.0, 1180.0)
    assert values(drawn, "height") == [40, 20, 10, 150, 36, 236]
    assert values(drawn, "bottom") == [0, 44, 40, 64, 50, 64, 50, 204, 200, 240, 0, 240]
    assert re.findall(r">([^<]+)<", drawn) == ["200", "100", "−50", "750", "180", "1,180"]
    steps = re.findall(r'<div><div(?: class="(\w+)")? style', drawn)
    assert steps == ["", "", "", "", "rest", "whole"]  # red is what the model missed
    assert (
        "In PLN: accrued interest 200, pull to par 100, roll-down −50, change in yields 750, "
        "unexplained 180, real result 1,180." in drawn
    )
    # A part that is too small to see has 3 pixels, and a negative one goes down.
    small = tabs.result_stairs([500.0, 0.0, 0.0, 690.0], -10.0, 1180.0)
    assert values(small, "height")[-2:] == [3, 234]
    assert values(small, "bottom")[-4:-2] == [234, 241]
    with pytest.raises(ValueError):  # a part is missing
        tabs.result_stairs([200.0, 100.0], 0.0, 300.0)


def test_verdicts():
    passed, partly = tabs.verdict("passed"), tabs.verdict("partly")
    assert passed.endswith("</svg>passed</span>") and partly.endswith("</svg>partly</span>")
    assert "l2.5 2.5" in passed and "l2.5 2.5" not in partly  # the tick


# --- Sentences and tables on the finished pages --------------------------------------------------


def check(built, tab, expected):
    """All expected texts are on the tab, and no other text there has a result in it."""
    shown = [text for names, text in built.page.texts if f"tab-{tab}" in names]
    page = " | ".join(shown)
    assert [text for text in expected if text not in page] == []
    assert [text for text in shown if numbers(text) and not any(text in e for e in expected)] == []


def in_table(row):
    """Cells of a row as they follow each other on the page. An empty cell has no text."""
    return " | ".join(cell for cell in row if cell)


def marked_rows(built, tab):
    """Names of the rows highlighted in the table of a tab."""
    names = re.findall(r'<tr class="longest"><th scope="row">([^<]+)<', html_of(built, tab))
    return [name.replace("\u00a0", " ") for name in names]


def signed(value, spec="+,.0f"):
    return words.show(value, spec)


def test_portfolio(built):
    bonds, prices, risk = by_maturity(built), built.tables["pricing"], built.tables["risk"]
    longest, quantity = bonds.index[-1], bonds["quantity"].iloc[0]
    value = quantity * prices.loc[bonds.index, "dirty_price"]
    total, dv01 = value.sum(), risk.loc[bonds.index, "position_dv01"]
    average_yield = (value * prices["ytm_pct"]).sum() / total
    duration = (value * risk["modified_duration"]).sum() / total
    share, risk_share = 100 * value / total, 100 * dv01 / dv01.sum()

    paid = built.tables["payments"]
    paid = paid.assign(year=paid["date"].str[:4], total=paid["coupon"] + paid["principal"])
    yearly = paid.groupby("year")[["coupon", "principal", "total"]].sum()
    ending = {f"{day:%Y}": series for series, day in bonds["maturity"].items()}

    def spoken(title, shares):
        return f"{title}: " + ", ".join(f"{s} {x:.1f}%" for s, x in shares.items()) + "."

    check(built, "portfolio", [
        f"These {words.in_words(len(bonds))} bonds will pay me PLN {yearly['total'].sum():,.0f} by "
        f"{bonds['maturity'].iloc[-1]:%Y}. | They’re worth PLN {total:,.0f} today. The payments "
        f"are PLN {yearly['principal'].sum():,.0f} of principal and "
        f"PLN {yearly['coupon'].sum():,.0f} of coupons. I hold {quantity} of each bond.",
        "Payments by year, in PLN: "
        + ", ".join(f"{year} {amount:,.0f}" for year, amount in yearly["total"].items()) + ".",
        in_table(
            in_table([f"{amount:,.0f}{amount / 1000:.0f}", ending.get(year)])
            for year, amount in yearly["total"].items()
        ),
        " | ".join(f"{year}’{year[2:]}" for year in yearly.index),
        "What the portfolio pays me each year, in PLN thousand. Black is the principal",
        f"Value today | PLN {total:,.0f} | {quantity} of each bond at the dirty price of "
        f"{words.day(built.tables['summary'].at['valuation day', 'date'])}.",
        f"Average yield | {average_yield:.2f}% | Yield to maturity, weighted by value.",
        f"Modified duration | {duration:.2f} | If yields rise by 1 pp, I lose about "
        f"{duration:.1f}%.",
        f"DV01 | PLN {dv01.sum():,.1f} | What I lose for every 0.01 pp.",
        *(
            in_table([
                series, f"{bond['coupon_pct']:.2f}%", words.short_day(bond["maturity"]),
                f"{prices.at[series, 'clean_price']:,.2f}",
                f"{prices.at[series, 'accrued_interest']:,.2f}",
                f"{prices.at[series, 'dirty_price']:,.2f}", f"{prices.at[series, 'ytm_pct']:.2f}%",
                f"{value[series]:,.0f}",
            ]) for series, bond in bonds.iterrows()
        ),
        f"Portfolio | {average_yield:.2f}% | {total:,.0f}",
        f"Each bond is {round(2 * share.min()) / 2:g}% to {round(2 * share.max()) / 2:g}% of the "
        f"value. {bonds.index[-2]} and {longest} together carry {risk_share.iloc[-2:].sum():.0f}% "
        "of the risk.",
        spoken("Share of the value", share),
        " | ".join(f"{series} | {part:.1f}%" for series, part in share.items()),
        spoken("Share of the risk", risk_share),
        " | ".join(f"{part:.1f}%" for part in risk_share),
        "The two bars list the bonds in the same order. If every bond were equally risky, they’d "
        f"look the same. Yellow is {longest}.",
    ])
    assert marked_rows(built, "portfolio") == [longest]


def test_yield_curve(built):
    rates, forwards = (built.tables["curve_yearly"][name] for name in ("spot_pct", "forward_pct"))
    exact = pd.read_csv(built.folder / "curve_yearly.csv").set_index("years")
    last, last_word = len(rates), words.in_words(len(rates))
    worth = 1000 / (1 + rates / 100) ** rates.index
    dip = min(range(3, last + 1), key=lambda year: forwards[year] - forwards[year - 1])
    difference = (100 * (exact["spot_pct"] - exact["reference_pct"])).dropna()
    count = len(built.inputs["quotes"])
    check(built, "curve", [
        f"Lending to Poland for {last_word} years pays "
        f"{exact.at[last, 'spot_pct'] - exact.at[1, 'spot_pct']:.1f} pp more than for one. | "
        f"The black hill is the yearly rate for a single payment after 1 to {last} years. The "
        "white steps are the forward rates, one for each separate year.",
        f"Polish yield curve from {rates[1]:.2f}% for one year to {rates[last]:.2f}% for "
        f"{last_word} years, with forward rates",
        " | ".join([
            *(f"{rate:.2f}%" for rate in rates), *(f"{rate:.2f}" for rate in forwards.dropna()),
        ]),
        " | ".join(["1 year", *map(str, range(2, last)), f"{last} years"]),
        f"One year | {rates[1]:.2f}% | What the state pays for a one-year loan.",
        f"{last_word.capitalize()} years | {rates[last]:.2f}% | The longest full year my bonds "
        "cover.",
        f"Bonds used | {count} | Treasury bonds from the official fixing, added one by one.",
        f"Vs an independent curve | {difference.abs().mean():.1f} bp | Average difference from "
        f"{difference.index[0]} to {difference.index[-1]} years. I set the limit at 5 beforehand.",
        f"PLN 1,000 paid in {last_word} years is worth PLN {worth[last]:,.0f} today",
        *(
            in_table([
                f"{year} year{'' if year == 1 else 's'}", f"{rates[year]:.2f}%",
                "" if year == 1 else f"{forwards[year]:.2f}%", f"PLN {worth[year]:,.0f}",
            ]) for year in rates.index
        ),
        f"Sort the {count} bonds from the shortest to the longest.",
        "It doesn’t say where rates will go. The dip in year "
        f"{words.in_words(dip)} comes from a few bonds priced slightly off a smooth curve. My "
        "method has to hit every price exactly, so it shows up here.",
    ])
    assert marked_rows(built, "curve") == [f"{last} years"]


def test_scenarios(built):
    whole = built.tables["scenarios_grid"].xs(WHOLE, level="series")
    results, march = built.tables["scenarios"], built.tables["spread"].iloc[0]
    bonds, risk = built.portfolio["series"], built.tables["risk"].loc[WHOLE]
    up, last = whole.loc[1], len(built.tables["curve_yearly"])
    change, by_duration = round(up["change"]), round(up["from_duration"])
    share = f"{signed(100 * up['change'] / risk['value'], '+.2f')}%"

    near = whole.loc[-2:2]
    formula = (near["from_duration"] + near["from_convexity"] - near["change"]).abs().max()
    shape = results.loc[LAST_SCENARIOS, "error"].abs().mean()
    digits = len(f"{shape:.0f}") - 2
    steeper, flatter = -results.loc[LAST_SCENARIOS, "change"]
    before, after = built.inputs["march_series"]
    absent = words.in_words(sum(not (s in before and s in after) for s in bonds))
    polish, german, wider = (f"{move:.0f}" for move in march)

    names = {
        "parallel -2 pp": "Curve down 2 pp | Every rate falls by 2 pp",
        "parallel -1 pp": "Curve down 1 pp | Every rate falls by 1 pp",
        "parallel +1 pp": "Curve up 1 pp | Every rate rises by 1 pp",
        "parallel +2 pp": "Curve up 2 pp | Every rate rises by 2 pp",
        "bear steepening": "Steepening | The 10-year rate rises by 1 pp, the one-year rate stays",
        "bear flattening": "Flattening | The one-year rate rises by 1 pp, the 10-year rate stays",
        "March 2026": "March 2026 | The real move from 27 February to 31 March",
    }
    check(built, "scenarios", [
        "A fall in yields helps me more than a rise hurts. | If the whole curve falls by 1 pp, I "
        f"gain PLN {whole.at[-1, 'change']:,.0f}. If it rises by 1 pp, I lose PLN {-change:,}. "
        "The difference comes from convexity.",
        "Result of the portfolio for a change in yields from −3 to +3 percentage points: from "
        f"{signed(whole.at[-3, 'change'])} to {signed(whole.at[3, 'change'])}",
        f"{signed(change)} | at +1.00 pp",
        f"Duration alone | {signed(by_duration)} | Always {risk['modified_duration']:.2f}% for "
        "every 1 pp.",
        f"Convexity and the rest | {signed(change - by_duration)} | The bend helps me in both",
        f"Repriced in full | PLN {signed(change)} | Every payment discounted again.",
        f"Of the portfolio | {share} | I hold bonds worth PLN {risk['value']:,.0f}.",
        f"Duration and convexity get within PLN {10 * math.ceil(formula / 10)} when all rates move "
        "together by up to 2 pp. When only one end of the curve moves, they’re off by about "
        f"PLN {round(shape, -digits):,.0f}.",
        *(
            f"{name} | {signed(results.at[key, 'change'])} | "
            f"{signed(100 * results.at[key, 'change'] / risk['value'], '+.2f')}% | "
            f"{signed(results.at[key, 'estimate'])} | "
            f"{signed(results.at[key, 'estimate'] - results.at[key, 'change'])}"
            for key, name in names.items()
        ),
        f"Steepening costs PLN {steeper:,.0f} | Long rates go up",
        f"Steepening costs PLN {steeper:,.0f}: the curve today and after the move | 1 year | "
        f"{last} years",
        f"Flattening costs PLN {flatter:,.0f} | Short rates go up",
        f"Flattening costs PLN {flatter:,.0f}: the curve today and after the move | 1 year | "
        f"{last} years",
        "The war in Iran pushed up oil prices, and investors feared higher inflation. Polish "
        "yields rose even though the central bank cut its rate that month. "
        f"The Polish 10-year yield rose by {polish} basis points in a month, and German yields "
        f"rose by {german}. The other {wider} come from a wider spread to Bunds. The same move "
        f"today would cost me PLN {-results.at['March 2026', 'change']:,.0f}.",
        f"{german} basis points in Germany too, {wider} in Poland only | {german} | {wider} | "
        "German yields rose too | Poland only: a wider spread to Bunds",
        "These are what-ifs, and I don’t say how likely each one is. March 2026 is a replay on "
        f"today’s portfolio, and {absent} of the {words.in_words(len(bonds))} bonds weren’t quoted "
        f"back then. Splitting {polish} into {german} and {wider} is only subtraction, so it "
        "doesn’t prove what caused the rise.",
    ])
    assert list(results.index) == list(names)  # no scenario is missing
    marks = re.findall(r'<span class="mark">([^<]+)</span>', html_of(built, "scenarios"))
    assert marks == [signed(results.at[name, "error"]) for name in LAST_SCENARIOS]


def test_one_year_return(built):
    tables, bonds = built.tables, by_maturity(built)
    year, grid = tables["returns"].loc["curve unchanged"], tables["returns_grid"]
    result = year["coupon"] + year["pull_to_par"] + year["roll_down"]
    up, room, longest = round(grid.at[1, "result"]), tables["break_even"], bonds.index[-1]
    total, half = room.loc[WHOLE], [f"{year[name]:,.0f}" for name in ("pull_to_par", "roll_down")]

    # The zero lies on the straight line between two neighbouring steps of the slider.
    after = grid.index[grid["result"] < 0][0]
    low, high = grid.at[after, "result"], grid.at[after - 0.25, "result"]
    zero = after - 0.25 * low / (low - high)
    more_room = 100 * year["roll_down"] / year["value"] / total["modified_duration_after"]
    settlement = built.inputs["quotes"]["settlement_date"].iloc[0]
    left = (bonds["maturity"].iloc[0] - settlement).days / 365 - 1  # after a year

    def in_row(name, bond):
        return in_table([
            name, f"{bond['ytm_pct']:.2f}%", f"{bond['modified_duration_after']:.2f}",
            f"{bond['break_even_pp']:.2f} pp", f"{bond['full_break_even_pp']:.2f} pp",
        ])

    moves = ["−3 pp", "−2 pp", "−1 pp", "no move", "+1 pp", "+2 pp", "+3 pp"]
    results = [signed(grid.at[shift, "result"]) for shift in range(-3, 4)]

    check(built, "return", [
        f"If yields rise by 1 percentage point, I still earn PLN {up:,}. | That’s after holding",
        "Result after a year by the move of the curve: "
        + ", ".join(map(" ".join, zip(moves, results))) + ".",
        f"zero at about +{zero:.1f} pp",
        f"{signed(up)} | at +1.00 pp",
        f"Coupons | +{year['coupon']:,.0f} | Paid in cash, whatever happens to yields.",
        f"Pull to par | +{half[0]} | Prices drift to PLN 1,000.",
        f"Roll-down | +{half[1]} | A shorter bond gets a lower yield.",
        f"Change in yields | {signed(grid.at[1, 'yield_change'])} | The only part that depends on",
        f"{longest} pays the highest yield, {room.at[longest, 'ytm_pct']:.2f}%, but its break-even "
        f"is only {room.at[longest, 'full_break_even_pp']:.2f} pp. Once the yield is up by that "
        "much, a whole year of income is gone.",
        *(in_row(series, room.loc[series]) for series in bonds.index),
        in_row("Portfolio", total),
        # The second sentence is for phones, where the table has no bars.
        f"The bar for {bonds.index[0]} is cut. After a year it has only "
        f"{words.in_words(round(12 * left))} months left, so its break-even means little."
        f"After a year {bonds.index[0]} has only "
        f"{words.in_words(round(12 * left))} months left, so its break-even means little.",
        f"Without a move in yields I earn {100 * result / year['value']:.2f}% | That’s "
        f"PLN {result:,.0f} from three sources. Most of it is coupons.",
        f"Coupons {year['coupon']:,.0f}, pull to par {half[0]}, roll-down {half[1]}. | "
        f"Coupons, {year['coupon']:,.0f} | pull to par {half[0]} and roll-down {half[1]}",
        f"Why the chart crosses zero at {zero:.1f} pp and not at "
        f"{total['full_break_even_pp']:.2f} | The break-even of "
        f"{total['full_break_even_pp']:.2f} pp counts from each bond’s own yield "
        "today. In the chart the whole curve moves. After a year every bond is shorter and rolls "
        f"down to a lower yield, which gives me about {more_room:.2f} pp more room.",
        "Blue bars are gains, red ones are losses, and the black one is where the slider stands. "
        f"Even at +2 pp I’d still earn PLN {grid.at[2, 'result']:,.0f}.",
    ])
    assert marked_rows(built, "return") == [longest]


def worst_of(results, share):
    """The worst results from the smallest one. share: 0.05 for the 95% level."""
    return sorted(results)[:int(len(results) * share + 0.5)]


def test_risk(built):
    months = pd.read_csv(built.folder / "var_results.csv")
    results, value = months["result"], built.tables["risk"].at[WHOLE, "value"]
    worst, far = worst_of(results, 0.05), worst_of(results, 0.01)
    limit, average = -worst[-1], -sum(worst) / len(worst)
    daily = built.tables["var"].loc[("daily, last 250 days", 95)]

    # Bad months are in one period when they end less than 21 trading days apart.
    def periods(limit):
        places = months.index[results <= limit]
        return np.split(places, np.flatnonzero(np.diff(places) >= 21) + 1)

    near, distant = periods(worst[-1]), periods(far[-1])
    bad_years = months.loc[results <= worst[-1], "date"].str[:4].value_counts()
    names, counts = [], [len(period) for period in near]
    for period in near:
        first, last = (pd.Timestamp(months.at[place, "date"]) for place in (period[0], period[-1]))
        if first.month == last.month:
            names.append(f"{last:%B %Y}")
        else:
            names.append(f"{first:%b} to {last:%b %Y}")  # no period here has two years

    days = built.inputs["yields_pl"]["date"]
    last_day = pd.Timestamp(months.at[results.idxmin(), "date"])
    first_day = days[days[days == last_day].index[0] - 21]

    tested = pd.read_csv(built.folder / "backtest.csv")
    failed = tested.groupby(tested["date"].str[:4])["exceeded"].sum()
    in_words = words.in_words(failed.max())
    until = f"{failed.index[-1]} to {pd.Timestamp(tested['date'].iloc[-1]):%b}"
    years = [*failed.index[:-1], until]
    history = f"{days.iloc[0]:%Y}"
    edges = range(int(results.min() // 5000), int(-(-results.max() // 5000)) + 1)
    axis = [words.show(5 * edge, "+.0f") for edge in edges if edge % 5 == 0]
    count = words.in_words(len(distant))
    events = (
        " In 2022 inflation in Poland passed 17%, and the central bank raised its main rate to "
        "6.75%."
    ) if bad_years.idxmax() == "2022" else ""

    check(built, "risk", [
        f"In 95 out of 100 months I’d lose less than PLN {limit:,.0f}. | I ran today’s portfolio "
        f"through {len(results):,} monthly yield changes since {history}. In the worst five months "
        f"out of a hundred the average loss was PLN {average:,.0f}.",
        f"Distribution of {len(results):,} simulated monthly results, with the worst five percent "
        "in red",
        f"VaR 95% | −{limit:,.0f}",
        f"Red is the worst 5%, {len(worst)} of {len(results):,} results",
        " | ".join([*axis, "Result of one month, in PLN thousand."]),
        f"Monthly VaR 95% | PLN {limit:,.0f} | {100 * limit / value:.1f}% of the portfolio.",
        f"Expected shortfall | PLN {average:,.0f} | The average of the worst 5%.",
        f"Monthly VaR 99% | PLN {-far[-1]:,.0f} | From the {len(far)} worst results, all in "
        f"{count} period{'s' if len(distant) > 1 else ''} of "
        f"{months.at[distant[0][0], 'date'][:4]}.",
        f"Daily VaR 95% | PLN {daily['var']:,.0f} | From the last 250 days. This one I can test.",
        "Every day I set the VaR from the past 250 days and check the next day against it. In this "
        f"backtest it failed on {failed.sum()} days and I expected {len(tested) * 13 / 251:.0f}. "
        f"But {in_words} of them were in {failed.idxmax()}.",
        "Days with a loss bigger than the daily VaR: "
        + ", ".join(f"{year} {days}" for year, days in zip(years, failed))
        + ". I expected about 13 a year.",
        " | ".join([*map(str, failed), "expected: about 13 a year", *years]),
        f"{words.in_words(len(near)).capitalize()} bad periods make up the whole red tail | "
        f"The {len(worst)} worst results overlap, and most of them come from {bad_years.idxmax()}. "
        f"The single worst month, from {words.period(first_day, last_day)}, would cost "
        f"PLN {-results.min():,.0f}.{events} | How many of the {len(worst)} ended in each period",
        " | ".join(f"{name} | {count}" for name, count in zip(names, counts)),
        f"The average month in the red part costs PLN {average:,.0f}",
        in_table(["One month, 95%", f"{limit:,.0f}", f"{average:,.0f}",
                  f"{100 * limit / value:.2f}%"]),
        in_table(["One month, 99%", f"{-far[-1]:,.0f}", f"{-sum(far) / len(far):,.0f}",
                  f"{-100 * far[-1] / value:.2f}%"]),
        in_table(["One day, 95%", f"{daily['var']:,.0f}", f"{daily['es']:,.0f}",
                  f"{100 * daily['var'] / value:.2f}%"]),
        f"If something hasn’t happened since {history}, it isn’t in here. The backtest checks only "
        "the daily VaR. The monthly one I can’t test properly on so few separate months.",
    ])
    assert marked_rows(built, "risk") == ["One month, 95%"]


def test_bonds_vs_stocks(built):
    weeks = pd.read_csv(built.folder / "equity.csv")
    weeks = weeks.set_index(pd.to_datetime(weeks["date"]))
    stocks, bonds = weeks["wig20_pct"], weeks["portfolio_pct"]

    def correlation(chosen):
        return np.corrcoef(stocks[chosen], bonds[chosen])[0, 1]

    rolling = pd.Series({
        weeks.index[end - 1]: correlation(weeks.index[end - 52:end])
        for end in range(52, len(weeks) + 1)
    })
    whole = correlation(weeks.index)
    by_year = {year: correlation(weeks.index.year == year) for year in weeks.index.year.unique()}
    limits = {year: 2 / (weeks.index.year == year).sum() ** 0.5 for year in by_year}
    strongest = max(by_year, key=by_year.get)
    rest = correlation(weeks.index.year != strongest)

    worst = weeks.nsmallest(10, "wig20_pct")
    mean, gains = worst["portfolio_pct"].mean(), (worst["portfolio_pct"] > 0).sum()
    counts = worst.index.year.value_counts()
    in_year = worst[worst.index.year == counts.idxmax()]["portfolio_pct"]
    groups = {
        "Ten worst weeks for stocks": worst, "All weeks when stocks fell": weeks[stocks < 0],
        "All weeks": weeks,
    }
    middles = [year for year in range(rolling.index[0].year, rolling.index[-1].year + 1)
               if rolling.index[0] <= pd.Timestamp(year, 7, 1) <= rolling.index[-1]]

    def in_row(name, group):
        result = group["portfolio_pct"]
        return in_table([
            name, f"{(result > 0).sum()} of {len(group)}", f"{100 * (result > 0).mean():.0f}%",
            f"{signed(result.mean(), '+.2f')}%", f"{signed(group['wig20_pct'].mean(), '+.2f')}%",
        ])

    check(built, "stocks", [
        "The black shape is the correlation of weekly changes with WIG20 over the past 52 weeks. "
        f"In {(rolling.abs() < 2 / 52 ** 0.5).sum()} of {len(rolling)} weeks it sits in the white "
        "band, where it could be chance.",
        "Rolling 52-week correlation of the portfolio and WIG20, from "
        f"{rolling.index[0]:%B %Y} to {rolling.index[-1]:%B %Y}",
        f"{signed(rolling.max(), '+.2f')} | {rolling.idxmax():%b %Y}",
        f"{signed(rolling.min(), '+.2f')} | {rolling.idxmin():%b %Y}",
        " | ".join(map(str, middles)),
        f"Since {weeks.index[0]:%Y} | {signed(whole, '+.2f')} | Above the "
        f"{2 / len(weeks) ** 0.5:.2f} that could be chance, but most of it comes from {strongest}.",
        f"Ten worst weeks for stocks | {gains} of 10 | That’s how often my bonds gained.",
        f"Stocks in those weeks | {signed(worst['wig20_pct'].mean(), '+.1f')}% | WIG20, on "
        "average.",
        f"My bonds in those weeks | {signed(mean, '+.2f')}% | On average, almost nothing.",
        "Before counting I set a rule: at least 8 gains out of 10 and a positive average would "
        f"mean my bonds usually protect. I got {gains} gains and an average of "
        f"{signed(mean, '+.2f')}%.",
        *(in_row(name, group) for name, group in groups.items()),
        f"{words.in_words(len(in_year)).capitalize()} of the ten weeks were in {counts.idxmax()}, "
        f"and my bonds gained in {words.in_words((in_year > 0).sum())} of them. In the other "
        f"{words.in_words(10 - len(in_year))} they gained every time. I noticed this after "
        "counting, so it isn’t a test.",
        f"In {words.listed([str(y) for y in by_year if abs(by_year[y]) >= limits[y]])} they moved "
        "together",
        "Correlation by year: "
        + ", ".join(f"{year} {signed(rho, '+.2f')}" for year, rho in by_year.items())
        + ". The grey band runs from −0.28 to +0.28.",
        " | ".join(signed(rho, "+.2f") for rho in by_year.values()),
        " | ".join(f"’{year % 100}" if number else str(year)
                   for number, year in enumerate(by_year)),
        f"The number for the whole period comes mostly from {strongest}. Without that year it’s "
        f"{signed(rest, '+.2f')}, as good as zero. These numbers also don’t say why bonds and "
        "stocks move together.",
    ])
    assert marked_rows(built, "stocks") == ["Ten worst weeks for stocks"]


def test_checks(built):
    bonds, facts = by_maturity(built), built.tables["summary"]["date"]
    period = words.period(facts["valuation day"], facts["later fixing"])

    # The real result, from the prices of both days and without the tables of ``explain``.
    def values_of(quotes):
        prices = pricing.price_table(quotes).set_index("series").loc[bonds.index, "dirty_price"]
        return (prices * bonds["quantity"]).sum()

    actual = values_of(built.inputs["new_quotes"]) - values_of(built.inputs["quotes"])
    amount = built.tables["explain"]["amount"]
    parts = [amount[name] for name in
             ("coupon", "pull-to-par", "roll-down", "estimate of the yield change")]
    missed = actual - sum(parts)
    limit = max(300, abs(amount["yield change"]) / 10)
    steps = [signed(part, ",.0f") for part in [*parts, missed, actual]]
    names = ["Accrued interest", "Pull to par", "Roll-down", "Change in yields", "Unexplained",
             "Real result"]

    table = pricing.price_table(built.inputs["quotes"])
    table = table[table["years_to_maturity"] > 1]
    fixing = 100 * (table["ytm_pct"] - table["fixing_yield_pct"]).abs()
    exact = pd.read_csv(built.folder / "curve_yearly.csv").set_index("years")
    curve = 100 * (exact["spot_pct"] - exact["reference_pct"]).dropna().abs()
    tested = pd.read_csv(built.folder / "backtest.csv")
    failed = tested.groupby(tested["date"].str[:4])["exceeded"].sum()
    expected = f"{len(tested) * 13 / 251:.0f}"

    whole = built.tables["scenarios_grid"].xs(WHOLE, level="series").loc[-2:2]
    formula = (whole["from_duration"] + whole["from_convexity"] - whole["change"]).abs().max()
    one_end = built.tables["scenarios"].loc[LAST_SCENARIOS]
    one_end = (one_end["estimate"] - one_end["change"]).abs().max()
    results = pd.read_csv(built.folder / "var_results.csv")
    bad = results[results["result"] <= worst_of(results["result"], 0.05)[-1]]
    maturity = bonds["maturity"].iloc[-1]
    left = (maturity - built.inputs["quotes"]["settlement_date"].iloc[0]).days / 365
    compared = f"{curve.index[0]} to {curve.index[-1]} years"

    check(built, "checks", [
        f"One real month earned PLN {actual:,.0f}. My model explained all but PLN "
        f"{abs(missed):,.0f}. | From {period} yields fell and the portfolio gained. I split the "
        "gain into its sources (a P&L explain). The red line is the part my model can’t explain.",
        "In PLN: " + ", ".join(f"{n.lower()} {step}" for n, step in zip(names, steps)) + ".",
        " | ".join(steps),
        f"My yields vs the official fixing | {fixing.max():.1f} bp | The biggest difference",
        f"My curve vs an independent one | {curve.mean():.1f} bp | The average difference from "
        f"{compared}.",
        f"Backtest of the daily VaR | {failed.sum()} vs {expected} | Days with a loss",
        f"My yields | vs the official fixing, {len(table)} bonds with over a year left | "
        f"{fixing.max():.2f} bp at most | Limit: 0.5 bp, the rounding of the fixing | "
        "0.5 bp, the rounding of the fixing | passed",
        f"My curve | vs an independent curve, {compared} | {curve.mean():.1f} bp on average, "
        f"{curve.max():.1f} at most | Limit: 5 on average, 15 at most | 5 on average, 15 at most | "
        "passed",
        "Quick formula | duration and convexity vs full repricing | "
        f"within PLN {10 * math.ceil(formula / 10)} for moves up to 2 pp, off by {one_end:,.0f} "
        "when one end moves | No limit set | no limit set | partly",
        f"Daily VaR | backtest on {len(tested):,} days | a bigger loss on {failed.sum()} days, "
        f"{words.in_words(failed.max())} of them in {failed.idxmax()} | Limit: about {expected} "
        f"days | about {expected} days | partly",
        f"One real month | P&L explain, {period} | PLN {abs(missed):,.0f} unexplained | "
        f"Limit: PLN {limit:,.0f} | PLN {limit:,.0f} | passed",
        "The main results | recalculated with separate code | differences under PLN 0.01 | "
        "Limit: PLN 0.01 | PLN 0.01 | passed",
        f"My history starts in {built.inputs['yields_pl']['date'].iloc[0]:%Y}, so the risk model "
        "knows only a few years. Most of its bad results come from "
        f"{bad['date'].str[:4].mode()[0]}.",
        f"My longest bond repays in {maturity:%B %Y}. The curve ends there, at {left:.1f} years, "
        "so I have no 10-year rate of my own.",
        f"The PLN {abs(missed):,.0f} is small partly because I read the change in yields from the "
        "same bond prices I’m explaining.",
    ])
    assert marked_rows(built, "checks") == []


# --- Sizes on the finished pages -----------------------------------------------------------------


def sizes(built, tab, pattern):
    return [float(size) for size in re.findall(pattern, html_of(built, tab))]


BAR = r'<div class="bc[^"]*"><div class="hp"><div style="width: ([\d.]+)%'


def test_sizes_on_portfolio(built):
    paid = built.tables["payments"]
    yearly = paid.groupby(paid["date"].str[:4])[["coupon", "principal"]].sum()
    scale = 226 / yearly.sum(axis=1).max()
    for name, column in (("coupons", "coupon"), ("principal", "principal")):
        heights = sizes(built, "portfolio", rf'class="{name}" style="height: ([\d.]+)px')
        assert heights == pytest.approx(scale * yearly[column], abs=0.06)

    held = built.tables["risk"].loc[by_maturity(built).index]
    parts = [*held["value_share_pct"], *held["dv01_share_pct"]]
    drawn = sizes(built, "portfolio", r'style="flex: ([\d.]+) 1 0"')
    assert drawn == pytest.approx(parts, abs=0.06)


def test_sizes_on_yield_curve(built):
    rates, forwards = (built.tables["curve_yearly"][name] for name in ("spot_pct", "forward_pct"))
    scale = 309.55 / forwards.max()
    dots = sizes(built, "curve", r'class="dot" style="left: [\d.]+%; top: ([\d.]+)px')
    assert dots == pytest.approx(336 - scale * rates, abs=0.06)
    steps = sizes(built, "curve", r"(?<=[ \d])V([\d.]+)(?= H\d+ ?[V\"])")
    assert steps[:len(rates) - 1] == pytest.approx(336 - scale * forwards.dropna(), abs=0.06)
    worth = (1 + rates / 100) ** -rates.index
    assert sizes(built, "curve", BAR) == pytest.approx(100 * worth / worth.max(), abs=0.06)


def test_sizes_on_scenarios(built):
    results = built.tables["scenarios"]["change"]
    longest = 100 * results.abs() / results.abs().max()
    assert sizes(built, "scenarios", BAR) == pytest.approx(longest, abs=0.06)
    march = built.tables["spread"].iloc[0]
    parts = [round(march["bund_change_bp"]), round(march["spread_change_bp"])]
    for tab in ("overview", "scenarios"):  # the bar of March 2026 and the captions under it
        assert sizes(built, tab, r'style="flex: ([\d.]+) 1 0"') == parts * 2
    kinds = re.findall(r'<div class="bc (\w+)">', html_of(built, "scenarios"))
    assert kinds == ["gain" if result > 0 else "loss" for result in results]

    # Both small curves: the moved one is higher by the same number of points as in the scenario.
    rates, last = built.tables["curve_yearly"]["spot_pct"], len(built.tables["curve_yearly"])
    longer = (rates.index - 1) / 9  # 0 for one year, 1 for ten years
    moved = [rates + longer, rates + 1 - longer]
    scale = 80.1 / (max(curve.max() for curve in moved) - rates.min())
    drawn = re.findall(r'viewBox="0 0 800 130".*?</svg>', html_of(built, "scenarios"), re.DOTALL)
    for picture, curve in zip(drawn, moved, strict=True):
        _, before, after = paths(picture)
        for line, points in ((before, rates), (after, curve)):
            heights = [float(point.split()[1]) for point in line[1:].split(" L")]
            assert len(heights) == last
            assert heights == pytest.approx(106.2 - scale * (points - rates.min()), abs=0.06)


def test_marker_on_scenarios_follows_the_line(built):
    whole = built.tables["scenarios_grid"].xs(WHOLE, level="series")
    scale = 305.2 / (whole["change"].max() - whole["from_duration"].min())
    zero = 22.2 + scale * whole["change"].max()
    line = paths(html_of(built, "scenarios"))[4]
    points = [tuple(map(float, point.split())) for point in line[1:].split(" L")]
    for (x, y), (position, step) in zip(points, built.page.steps.items(), strict=True):
        shift, places = position / 4, step["places"]
        assert x == 400 * (shift + 3)
        assert number(places["--at"]) == pytest.approx(x / 24, abs=0.0051)  # in percent of 2400
        assert places["--dot"] == f"{y:g}px"
        assert y == pytest.approx(zero - scale * whole.at[shift, "change"], abs=0.06)
        top = 14 if shift > 0 else y + 26
        assert float(places["--box"].removesuffix("px")) == pytest.approx(top, abs=0.11)
        assert places["--captions"] == ("0" if -2.25 <= shift <= -0.5 else "1")
        pull = "-8px" if shift < -2.25 else "calc(-100% + 8px)" if shift > 2.25 else "-50%"
        assert places["--pull"] == pull


def test_bars_and_marker_on_one_year_return(built):
    results = built.tables["returns_grid"]["result"]
    scale = 265.5 / (results.max() - results.min())
    zero = 85 + scale * results.max()
    bars = re.findall(
        r'<div class="(earned|lost)[ \w]*" data-at="(-?\d+)" style="left: ([\d.]+)%; '
        r'top: ([\d.]+)px; height: ([\d.]+)px', html_of(built, "return"),
    )
    crossing = built.tables["summary"].at["shift with a zero one-year result", "number"]
    assert [int(position) for _, position, *_ in bars] == list(built.page.steps)
    for (kind, position, left, top, height), result in zip(bars, results, strict=True):
        shift, places = int(position) / 4, built.page.steps[int(position)]["places"]
        assert results[shift] == result
        assert kind == ("earned" if result > 0 else "lost")
        assert f"{left}%" == places["--at"]
        assert float(height) == pytest.approx(max(2, scale * abs(result)), abs=0.06)
        highest = float(top)
        assert highest == pytest.approx(zero - float(height) if result > 0 else zero, abs=0.11)
        # The marker starts at 40 pixels and ends on its bar.
        stem = float(places["--stem"].removesuffix("px"))
        assert 40 + stem == pytest.approx(highest, abs=1.1 if 0 < result < 2 / scale else 0.11)
        assert places["--zero"] == ("1" if abs(shift - crossing) > 0.72 else "0")

    # The dotted line and its caption stand between a gain and a loss, where the result is zero.
    dotted = sizes(built, "return", r'class="hp zero-l\w+" style="left: ([\d.]+)%')
    assert dotted == pytest.approx([100 * (crossing + 3) / 6] * 2, abs=0.0051)


def test_other_sizes_on_one_year_return(built):
    room = built.tables["break_even"].loc[by_maturity(built).index]
    longest = room["full_break_even_pp"][~room["short_maturity"]].max()
    widths = np.where(room["short_maturity"], 100, 86.5 * room["full_break_even_pp"] / longest)
    assert sizes(built, "return", BAR) == pytest.approx(widths, abs=0.06)
    assert html_of(built, "return").count('<div class="bc cut">') == 1

    year = built.tables["returns"].loc["curve unchanged"]
    parts = year[["coupon", "pull_to_par", "roll_down"]]
    flex = sizes(built, "return", r'style="flex: ([\d.]+) 1 0"')
    assert flex == pytest.approx(100 * parts / parts.sum(), abs=0.06)


def test_sizes_on_risk(built):
    results = pd.read_csv(built.folder / "var_results.csv")["result"]
    limit = -worst_of(results, 0.05)[-1]
    low, high = np.floor(results.min() / 5000), np.ceil(results.max() / 5000)
    counts = [((results >= 5000 * n) & (results < 5000 * (n + 1))).sum()
              for n in np.arange(low, high)]
    black, red, dashed = paths(html_of(built, "risk").split("</svg>")[0])
    drawn = [float(height) for height in re.findall(r"V([\d.]+) H\d+", black)]
    assert drawn.pop() == 286  # the ground on the right of the hill
    assert drawn == pytest.approx([286 - 268 * count / max(counts) for count in counts], abs=0.06)
    border = 50 * (-limit / 5000 - low)
    assert dashed == f"M{border:.1f} 70 L{border:.1f} 286".replace(".0 ", " ")
    assert red.endswith(f" H{dashed.split()[0][1:]} V286 Z")
    # The red part is the beginning of the black one.
    assert black.removeprefix("M-2400 286 H0 ").startswith(red[7:].rsplit(" H", 1)[0])

    tested = pd.read_csv(built.folder / "backtest.csv")
    failed = tested.groupby(tested["date"].str[:4])["exceeded"].agg(["sum", "size"])
    bars = sizes(built, "risk", r'style="height: ([\d.]+)px; background: var\(--\w+\)"')
    assert bars == pytest.approx(196 * failed["sum"] / failed["sum"].max(), abs=0.06)
    yellow = re.findall(r'px; background: var\(--(\w+)\)"', html_of(built, "risk"))
    more = failed["sum"] > failed["size"] * 13 / 251
    assert yellow == ["accent" if above else "quiet" for above in more]
    line = sizes(built, "risk", r'class="usual" style="bottom: ([\d.]+)px')
    assert line == pytest.approx([196 * 13 / failed["sum"].max()], abs=0.06)

    windows = built.tables["var_periods"].loc[[95], "windows"]
    periods = html_of(built, "risk").split('<div class="periods">')[1].split("</section>")[0]
    widths = [float(width) for width in re.findall(r'width: ([\d.]+)%"></div><strong>', periods)]
    assert widths == pytest.approx(100 * windows / windows.max(), abs=0.06)

    levels = built.tables["var"].loc[[MONTH, ("main", 99), ("daily, last 250 days", 95)]]
    amounts = levels[["var", "es"]].to_numpy().ravel()
    assert sizes(built, "risk", BAR) == pytest.approx(100 * amounts / amounts.max(), abs=0.06)


def test_sizes_on_bonds_vs_stocks(built):
    weeks = pd.read_csv(built.folder / "equity.csv").dropna()
    days, rolling = pd.to_datetime(weeks["date"]), weeks["rolling_correlation"]
    scale = min(270, 190 / rolling.max(), 80 / max(-rolling.min(), 0.01))
    hill = paths(html_of(built, "stocks"))[0]
    points = [tuple(map(float, point.split())) for point in hill[1:].rstrip(" Z").split(" L")]
    assert points[0] == (0, 196) and points[-1] == (600, 196)
    across, heights = zip(*points[1:-1], strict=True)
    passed = (days - days.iloc[0]).dt.days
    assert across == pytest.approx(600 * passed / passed.iloc[-1], abs=0.06)
    assert heights == pytest.approx(196 - scale * rolling, abs=0.06)

    band = 2 / 52**0.5
    chance = re.search(r'class="chance"[^>]*top: ([\d.]+)px; height: ([\d.]+)px',
                       html_of(built, "stocks"))
    assert float(chance[1]) == pytest.approx(196 - scale * band, abs=0.06)
    assert float(chance[2]) == pytest.approx(2 * scale * band, abs=0.06)

    groups = built.tables["equity_summary"]
    shares = 100 * groups["gains"] / groups["weeks"]
    assert sizes(built, "stocks", BAR) == pytest.approx(shares, abs=0.06)

    # Bars by year: 250 pixels for 1, or less when the number would leave the drawing. Red is a
    # year that stands out.
    years = built.tables["equity_correlation"]
    years = years[years.index.str.fullmatch(r"\d{4}")]
    scale = min(250, 121 / years["correlation"].max(), 82.55 / -years["correlation"].min())
    bars = re.findall(
        r'class="(up|down)" style="top: ([\d.]+)px; height: ([\d.]+)px; background: var\(--(\w+)',
        html_of(built, "stocks"),
    )
    for (way, top, height, color), (_, year) in zip(bars, years.iterrows(), strict=True):
        size = scale * abs(year["correlation"])
        assert way == ("up" if year["correlation"] > 0 else "down")
        assert float(height) == pytest.approx(size, abs=0.06)
        assert float(top) == pytest.approx(127 - size if way == "up" else 128, abs=0.06)
        assert color == ("loss" if year["correlation"] >= year["band"] else "quiet")


def test_sizes_on_checks(built):
    amount = built.tables["explain"]["amount"]
    parts = [amount[name] for name in ("coupon", "pull-to-par", "roll-down",
                                       "estimate of the yield change", "unexplained")]
    levels = np.cumsum([0, *parts])
    scale = 236 / levels.max()
    stairs = html_of(built, "checks").split('class="stairs"')[1].split("</section>")[0]
    drawn = [(float(bottom), float(height)) for bottom, height in
             re.findall(r'style="bottom: ([\d.]+)px; height: ([\d.]+)px"', stairs)]
    for (bottom, height), before, after in zip(drawn[:-1], levels[:-1], levels[1:], strict=True):
        assert bottom == pytest.approx(scale * min(before, after), abs=0.06)
        assert height == pytest.approx(max(3, scale * abs(after - before)), abs=0.06)
    assert drawn[-1] == (0, pytest.approx(scale * amount["actual result"], abs=0.06))


def test_limits_on_phones(built):
    """On phones the column with the limits is hidden, so each one is written under the result."""
    rows = html_of(built, "checks").split("<tbody>")[1].split("</tbody>")[0].split("</tr>")[:-1]
    limits = [
        re.search(r'<div class="phone">([^<]+)</div></td>\s*<td class="hp">([^<]+)</td>', row)
        for row in rows
    ]
    assert len(limits) == 6
    for limit in limits:
        assert limit[1].removeprefix("Limit: ").lower() == limit[2].lower()
    assert "div.phone { display: block; }" in built.page.style.split("(max-width: 620px)")[1]
