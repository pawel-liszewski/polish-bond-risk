"""The tabs Portfolio, Yield curve, Scenarios and One-year return.

First the charts, on numbers small enough to check by hand. Then the finished pages: every sentence
and every cell with a result is written here once more, from other tables than the page uses
wherever that is possible.
"""

import math
import re

import numpy as np
import pandas as pd
import pytest

from bondrisk import tabs, words
from test_charts import colors, values
from test_dashboard import WHOLE, by_maturity, html_of, number, numbers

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
    assert re.findall(r">([^<]+)<", drawn) == ["600", "1k", "11,300", "11k", "AB0128"]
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
    assert re.findall(r'class="(spot[^"]*)"', drawn) == ["spot", "spot mid", "spot last"]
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
    assert tabs.change_marker(1, changes, by_duration) == {"--dot": "302.2px", "--box": "14px"}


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
    return re.findall(r'<tr class="longest"><th scope="row">([^<]+)<', html_of(built, tab))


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
            in_table([f"{amount:,.0f}{amount / 1000:.0f}k", ending.get(year)])
            for year, amount in yearly["total"].items()
        ),
        " | ".join(f"{year}’{year[2:]}" for year in yearly.index),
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
        f"The Polish 10-year yield rose by {polish} basis points in a month, and German yields "
        f"rose by {german}. The other {wider} come from a wider spread to Bunds. The same move "
        f"today would cost me PLN {-results.at['March 2026', 'change']:,.0f}.",
        f"{german} basis points in Germany too, {wider} in Poland only | {german} | {wider} | "
        "German yields rose too | Poland only: a wider spread to Bunds",
        "These are what-ifs, and I don’t say how likely each one is. March 2026 is a replay on "
        f"today’s portfolio, and {absent} of the {words.in_words(len(bonds))} bonds weren’t quoted "
        f"back then. Splitting {polish} into {german} and {wider} is only subtraction, so it "
        "doesn’t say why yields rose.",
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
        f"The bar for {bonds.index[0]} is cut. After a year it has only "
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
