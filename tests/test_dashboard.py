"""Numbers on the finished page: none is typed by hand, and each one comes from the right file.

A test with ``built`` runs three times: for both pages made from invented data and for the real one
from ``output/``. The real one is skipped where the file is not available.
"""

import re
from itertools import chain
from string import Template

import numpy as np
import pandas as pd
import pytest

import invented
from bondrisk import dashboard, pricing, texts, words
from page_reader import NUMBER

WHOLE = "PORTFOLIO"
MONTH = ("main", 95)  # the monthly VaR 95%


def by_maturity(built):
    return built.portfolio.sort_values("maturity").set_index("series")


def return_parts(built):
    """Coupons, pull to par and roll-down for an unchanged curve, in percent of the value."""
    year = built.tables["returns"].loc["curve unchanged"]
    return [100 * year[name] / year["value"] for name in ("coupon", "pull_to_par", "roll_down")]


def single_years(table):
    return table[table.index.str.fullmatch(r"\d{4}")]


def html_of(built, tab):
    """The part of the file with one tab."""
    return built.html.split(f'id="tab-{tab}"')[1].split('<div class="page"')[0]


# --- No result is typed by hand ------------------------------------------------------------------

# Everything on the page that has a number and is not a result. A new sentence with a number typed
# by hand fails the tests until it is added here.
CONSTANT_PHRASES = [
    # names and units
    "DV01", "WIG20", "10-year", "March 2026", "1 pp", "1 bp", "0.01 pp", "0.0001", "1,000",
    "100 basis points", "one basis point", "One hundredth", "between two lines",
    # the first position of the slider, its ends and whole steps
    "by 1 percentage point", "+1.00 pp", "2 pp", "3 pp", "from −3 to +3 percentage points",
    # the curve starts with one year, and every second year is marked
    "loans of 1 to", "payment after 1 to", "for one year to", "than for one", "one-year",
    "1 year", "3 years", "5 years", "7 years", "from 2 to",
    # settings of the model
    "VaR 95%", "95 out of 100", "95 lose less than", "100 months", "100 simulated months",
    "other five months", "worst five months", "past 250 days", "× 13 / 251", "ten worst weeks",
    "52 weeks", "between −0.28 and +0.28", "from −0.28 to +0.28", "limit at 5",
    "from 27 February to 31 March", "worst five percent", "worst 5%", "red 5%", "VaR 99%",
    "last 250 days", "about 13 a year", "One month, 95%", "One month, 99%", "One day, 95%",
    "52-week", "Ten worst weeks", "of 10", "at least 8 gains", "of the ten weeks",
    "5 on average, 15 at most", "0.5 bp, the rounding of the fixing", "PLN 0.01",
    # formulas and definitions
    "(1 + ", "s1", "s2", "+1 means two things", "−1 always the opposite way", "differ by 1 ",
    "Two ways to lend for two years", "for two years", "Two years at", "one year at",
    "the next one at", "one single year", "One year pays", "One year, curve unchanged",
    "One-year return", "One real month", "in one month", "the German one by",
    # "one" that does not count anything
    "The one yearly rate", "What one", "from one bond", "one bond at a time", "adds one rate",
    "adds one point", "is one payment", "so one in", "the last one", "independent one",
    "one for each separate year", "one by one", "only one end", "each one is", "the black one",
    "one end moves", "Result of one month", "This one I can test", "The monthly one",
    "only one example",
    # words of the sentences on Portfolio, Scenarios and One-year return
    "two longest bonds", "The two bars", "three sources", "Once the yield", "crosses zero",
    "zero at about",
    # words of the sentences on Bonds vs stocks and Checks
    "close to zero", "good as zero", "curve, 2 to",
]
# Facts from outside our data. They are only on a page where 2022 has most of the worst months, so
# they are missing from both pages made from invented data.
OUTSIDE_PHRASES = ["passed 17%", "main rate to 6.75%"]
# Labels that are constant as a whole
CONSTANT_LABELS = {
    "0", "1", "+1", "−1", "−2−10+1+2", "−3−2−10+1+2+3", "now5 years10", "100%", "5 lose more",
    "2", "4", "6", "One year",  # years on the axis of the curve and the first number under it
    f"{texts.TESTS}+",  # test_page.py counts the tests
}

NO_MORE_DIGITS = r"(?![.,]?\d)"  # "1,000" is constant, but in 1,000.72 it is a part of a price
CONSTANT = re.compile("|".join(
    r"(?<![\d.,])" + re.escape(phrase) + (NO_MORE_DIGITS if phrase[-1].isdigit() else "")
    for phrase in sorted(CONSTANT_PHRASES + OUTSIDE_PHRASES, key=len, reverse=True)
))


def numbers(sentence):
    """Numbers of a sentence, also written as words, without those that are constant."""
    return [] if sentence in CONSTANT_LABELS else NUMBER.findall(CONSTANT.sub(" ", sentence))


def by_place(page):
    """Sentences grouped by the elements around them."""
    places = {}
    for names, sentence in page.texts:
        places.setdefault(tuple(names), []).append(sentence)
    return places


def test_list_of_constant_phrases_is_up_to_date(first):
    sentences = first.page.sentences()
    unused = [phrase for phrase in CONSTANT_PHRASES if not any(phrase in s for s in sentences)]
    assert unused == []
    assert CONSTANT_LABELS <= set(sentences)
    assert all(phrase in texts.YEAR_EVENTS for phrase in OUTSIDE_PHRASES)


def test_no_result_is_typed_by_hand(first, second):
    """A number, or a count written as a word, that is the same for other data was typed by hand.

    Lists of bonds and years are compared from the end, because they can have different lengths.
    """
    ours, others = by_place(first.page), by_place(second.page)
    assert ours.keys() == others.keys()
    same = [
        (number, one)
        for place in ours
        for one, other in zip(reversed(ours[place]), reversed(others[place]))
        for number, again in zip(numbers(one), numbers(other))
        if number == again
    ]
    assert same == []


# --- Every number has a source -------------------------------------------------------------------

# Files with the numbers of every place on the page. The first name found around a text decides.
SOURCES = {
    "term-coupon": "payments", "term-dirty": "pricing", "term-ytm": "pricing",
    "term-dmac": "risk pricing", "term-dmod": "risk", "term-conv": "scenarios_grid",
    "term-dv01": "risk pricing", "term-share": "risk", "term-curve": "curve_yearly summary",
    "term-boot": "summary", "term-fwd": "curve_yearly", "term-bp": "spread",
    "term-spread": "spread", "term-par": "pricing", "term-roll": "curve_yearly returns",
    "term-ret": "returns", "term-be": "break_even pricing", "term-var": "var", "term-es": "var",
    "term-bt": "backtest_years var", "term-rho": "equity_correlation", "term-pl": "explain",
    "tab-portfolio": "payments_yearly pricing risk break_even",
    "tab-curve": "curve_yearly discounted summary",
    "tab-scenarios": "scenarios scenarios_grid spread risk summary",
    "tab-return": "returns returns_grid break_even summary",
    "tab-risk": "var var_periods backtest_years summary",
    "tab-stocks": "equity_correlation equity_summary summary",
    "tab-checks": "explain summary backtest_years scenarios pricing",
    "hm": "scenarios_grid", "bars": "scenarios_grid pricing risk", "hill": "curve_yearly",
    "strip": "scenarios_grid", "t": "risk pricing scenarios_grid", "o1": "risk",
    "pair": "scenarios spread equity_correlation", "checks": "summary backtest_years explain",
    "kpis": "risk var break_even returns", "footer": "summary",
}


def written(table):
    """All numbers of a table as the page could write them, without signs."""
    cells = table.reset_index().to_numpy().ravel()
    values = [abs(cell) for cell in cells if isinstance(cell, (int, float)) and cell == cell]
    return {f"{value:,.{digits}f}" for value in values for digits in range(3)}


def worked_out(built):
    """Numbers that are not in the tables but follow from them, calculated here once more."""
    tables, bonds = built.tables, by_maturity(built)
    longest, payments = bonds.iloc[-1], tables["payments"]
    price = tables["pricing"].loc[longest.name]
    paid = payments[payments["series"] == longest.name]
    known = {*bonds.index, str(len(bonds)), str(longest["quantity"])}

    # payments and prices of the longest bond
    known |= {f"{longest['coupon_pct']:.2f}", f"{1000 - price['clean_price']:,.2f}"}
    known |= {f"{x:,.2f}" for x in (paid["coupon"] + paid["principal"]) / longest["quantity"]}
    known |= {*payments["date"].str[:4], *payments.groupby("series").size().astype(str)}
    known.add(f"{1 + price['ytm_pct'] / 100:.4f}")

    # dates and years
    dates, years = tables["summary"]["date"], single_years(tables["equity_correlation"]).index
    for day in pd.to_datetime([dates["valuation day"], dates["later fixing"]]):
        known |= {str(day.day), str(day.year)}
    known |= {dates["first day of the history"][:4], *years, *(year[2:] for year in years)}

    # the first position of the slider, +1 pp
    grid, rates = tables["scenarios_grid"].loc[(1, WHOLE)], tables["curve_yearly"]["spot_pct"]
    known |= {f"{rate + 1:.2f}" for rate in rates}
    known.add(f"{round(grid['change']) - round(grid['from_duration']):,}")

    # results in other units
    march, month = tables["spread"].iloc[0], tables["var"].loc[MONTH]
    known |= {f"{part:.1f}" for part in return_parts(built)}
    known.add(f"{march['polish_change_bp'] / 100:.2f}")
    known.add(f"{round(march['polish_change_bp']) - round(march['bund_change_bp'])}")
    known |= {f"{month['var'] / 1000:.1f}", f"{month['es'] / 1000:.1f}"}
    worst = tables["var_results"]["result"].min()
    known |= {f"{-5 * (worst // 5000):.0f}", f"{abs(5 - 5 * (month['var'] // 5000)):.0f}"}
    share = abs(tables["explain"].at["unexplained / actual result", "amount"])
    known.add(f"{np.floor(share) + 1:.0f}")

    # Portfolio: payments added up, coupons, dates and shares
    paid = tables["payments_yearly"]
    known |= {f"{total:,.0f}" for total in paid.sum()}
    known |= {f"{total / 1000:.0f}" for total in paid["total"]}
    known |= {f"{coupon:.2f}" for coupon in bonds["coupon_pct"]}
    known |= {text for day in bonds["maturity"] for text in (str(day.day), str(day.year))}
    known |= {str(year)[2:] for year in paid.index}
    shares = tables["risk"].loc[bonds.index]
    known |= {f"{round(2 * share) / 2:g}" for share in shares["value_share_pct"]}
    known.add(f"{shares['dv01_share_pct'].iloc[-2:].sum():.0f}")

    # Scenarios: errors of the quick formula, One-year return: months left to the shortest bond
    whole = tables["scenarios_grid"].xs(WHOLE, level="series").loc[-2:2]
    error = (whole["from_duration"] + whole["from_convexity"] - whole["change"]).abs().max()
    known.add(f"{10 * np.ceil(error / 10):.0f}")
    steeper, flatter = tables["scenarios"]["error"].abs()[["bear steepening", "bear flattening"]]
    known.add(f"{float(f'{(steeper + flatter) / 2:.1e}'):,.0f}")
    known.add(f"{12 * (tables['pricing'].at[bonds.index[0], 'years_to_maturity'] - 1):.0f}")

    # Risk: the axis in thousands, the periods and the days of the worst month
    known |= {"25", "50"}
    periods = tables["var_periods"]
    known |= {str(len(periods.loc[[level]])) for level in (95, 99)}
    for day in pd.to_datetime(dates[["worst month, first day", "worst month, last day"]]):
        known.add(str(day.day))

    # counts
    weeks = tables["equity_worst"]["portfolio_pct"]
    weeks.index = tables["equity_worst"]["date"].str[:4]
    known |= {str(count) for _, year in weeks.groupby(level=0) for count in
              (len(year), 10 - len(year), (year > 0).sum())}
    return known | {str((weeks > 0).sum()), str((weeks < 0).sum())}


def in_digits(number):
    """A count written as a word in digits: five and five times are 5, twice is 2."""
    word = number.lower().removesuffix(" times")
    word = {"once": "one", "twice": "two"}.get(word, word)
    return str(words.WORDS.index(word)) if word in words.WORDS else number


def test_every_number_has_a_source(built):
    """Every number is in one of the files of its place, or follows from the files."""
    known, unknown = worked_out(built), []
    for names, sentence in built.page.texts:
        found = [in_digits(number) for number in numbers(sentence)]
        if found:
            files = next(files for name, files in SOURCES.items() if name in names)
            source = known.union(*(written(built.tables[file]) for file in files.split()))
            unknown += [(number, sentence) for number in found if number not in source]
    assert unknown == []


# --- Every number is in its place ----------------------------------------------------------------


def sentences_on_overview(built):
    """Every sentence with a result, written once more without ``texts.CELLS``."""
    tables, bonds = built.tables, by_maturity(built)
    longest, risk, facts = bonds.iloc[-1], tables["risk"], tables["summary"]
    share, value = risk.at[longest.name, "dv01_share_pct"], risk.at[WHOLE, "value"]
    duration, month = risk.at[WHOLE, "modified_duration"], tables["var"].loc[MONTH]
    room, year = tables["break_even"].loc[WHOLE], tables["returns"].loc["curve unchanged"]
    march, rise = tables["scenarios"].loc["March 2026"], tables["spread"].iloc[0]
    weeks = tables["equity_worst"]["portfolio_pct"]
    history = facts.at["first day of the history", "date"][:4]
    tested, amount = tables["backtest_years"].loc[("main", "all days")], tables["explain"]["amount"]
    loss, last = -tables["scenarios_grid"].at[(1, WHOLE), "change"], len(tables["curve_yearly"])
    return [
        f"If Polish yields rise by 1 percentage point, this portfolio loses PLN {loss:,.0f}.",
        f"In PLN and in % of each bond’s value. I hold {longest['quantity']} of each, "
        f"PLN {value:,.0f} in total, and reprice every bond in full at each step.",
        f"The hill is what the Polish state pays for loans of 1 to {last} years (the yield curve). "
        "The dashed line is today.",
        f"Modified duration | {duration:.2f} | If yields rise by 1 pp, the portfolio loses about "
        f"{duration:.1f}% of its value.",
        f"Monthly VaR 95% | PLN {month['var']:,.0f} | In 95 out of 100 simulated months",
        f"Break-even | +{room['full_break_even_pp']:.2f} pp | If each bond’s yield",
        f"One-year return | {year['result_pct']:.2f}% | Coupons, pull to par and roll-down",
        f"The longest bond carries {share:.0f}% of the risk",
        f"{longest.name} repays last, in {longest['maturity']:%Y}. The longer I wait for the "
        "money, the higher the bond’s duration and the harder its price falls when yields rise. "
        f"I hold {longest['quantity']} of each bond, so one in {words.in_words(len(bonds))} "
        f"ends up with {share:.0f}% of the risk.",
        f"A repeat of March 2026 would cost PLN {-march['change']:,.0f}",
        f"That’s {-march['change_pct']:.1f}% of the portfolio in one month. The war in Iran had "
        "pushed up oil prices, and investors feared higher inflation. The Polish 10-year "
        f"yield rose by {rise['polish_change_bp']:.0f} basis points and the German one by "
        f"{rise['bund_change_bp']:.0f}.",
        f"{rise['bund_change_bp']:.0f} basis points in Germany too, "
        f"{rise['spread_change_bp']:.0f} in Poland only",
        f"In the ten worst weeks for Polish stocks since {history} they gained "
        f"{words.times((weeks > 0).sum())} and lost {words.times((weeks < 0).sum())}. Here’s the "
        "correlation with WIG20 by year.",
        f"{facts.at['largest difference from the fixing', 'number']:.1f} bp | The biggest",
        f"{facts.at['average difference from the reference curve', 'number']:.1f} bp | "
        f"The average difference from 2 to {last} years.",
        f"{tested['exceedances']:.0f} vs {tested['expected']:.0f} | Days with a loss bigger than",
        f"PLN {abs(amount['unexplained']):,.0f} | That’s how much of a "
        f"PLN {amount['actual result']:,.0f} result my model couldn’t explain.",
        f"Prices are from {words.day(facts.at['valuation day', 'date'])}. "
        f"My history starts in {history}, so the model has seen only a few years of the market. "
        "Totals can differ by 1 because of rounding.",
    ]


def test_sentences_on_overview(built):
    page = " | ".join(built.page.sentences())
    assert [text for text in sentences_on_overview(built) if text not in page] == []


def descriptions_for_screen_readers(built):
    """The same numbers as on the hill (every second year), above the bars and at whole steps."""
    rates = built.tables["curve_yearly"]["spot_pct"].iloc[::2]
    correlation = single_years(built.tables["equity_correlation"])["correlation"]
    band = built.tables["equity_correlation"].at["last 52 weeks", "band"]
    results = built.tables["returns_grid"]["result"]
    moves = zip(["−3 pp", "−2 pp", "−1 pp", "no move", "+1 pp", "+2 pp", "+3 pp"], range(-3, 4))
    return [
        "The curve today: " + ", ".join(
            f"{year} year{'' if year == 1 else 's'} {rate:.2f}%" for year, rate in rates.items()
        ) + ". The slider moves all of it.",
        "Correlation by year: " + ", ".join(
            f"{year} {words.show(rho, '+.2f')}" for year, rho in correlation.items()
        ) + f". The grey band runs from −{band:.2f} to +{band:.2f}.",
        "Result after a year by the move of the curve: " + ", ".join(
            f"{move} {words.show(results[shift], '+,.0f')}" for move, shift in moves
        ) + ".",
    ]


def test_descriptions_for_screen_readers(built):
    spoken = [text for names, text in built.page.texts if "sr" in names]
    assert spoken.pop() == spoken[1]  # the correlation by year is also on Bonds vs stocks
    assert spoken == descriptions_for_screen_readers(built)


def examples_in_the_panel(built):
    """The formula and the example of every term, written once more without ``texts.CELLS``."""
    tables, bonds = built.tables, by_maturity(built)
    shortest, longest, own = bonds.index[0], bonds.index[-1], bonds.iloc[-1]
    risk, prices = tables["risk"], tables["pricing"]
    bond, price, whole = risk.loc[longest], prices.loc[longest], risk.loc[WHOLE]
    above, coupon = prices["clean_price"].idxmax(), 10 * own["coupon_pct"]
    clean, dirty = f"{price['clean_price']:,.2f}", f"{price['dirty_price']:,.2f}"
    count = (tables["payments"]["series"] == longest).sum()
    up, rates = tables["scenarios_grid"].loc[(1, WHOLE)], tables["curve_yearly"]["spot_pct"]
    gap, last = round(up["change"]) - round(up["from_duration"]), len(rates)
    curve_bonds = f"{tables['summary'].at['bonds on the curve', 'number']:.0f}"
    march, room = tables["spread"].iloc[0], tables["break_even"]
    coupons, pull_to_par, roll_down = return_parts(built)
    worth = tables["returns"].at["curve unchanged", "roll_down"]
    month, years = tables["var"].loc[MONTH], single_years(tables["equity_correlation"])
    stand_out = years.index[years["correlation"].abs() > years["band"]]
    tested = tables["backtest_years"].loc["main"]
    failed = single_years(tested)["exceedances"].astype(int)
    band = tables["equity_correlation"].at["last 52 weeks", "band"]
    amount, dates = tables["explain"]["amount"], tables["summary"]["date"]
    share = abs(amount["unexplained / actual result"])
    return {
        "coupon": f"{longest} pays {own['coupon_pct']:.2f}%, so PLN {coupon:.2f} every "
                  f"{own['maturity']:%B} until {own['maturity']:%Y}. Then it also returns the "
                  "PLN 1,000.",
        "dirty": f"{longest}: {clean} + {price['accrued_interest']:,.2f} = PLN {dirty}.",
        "ytm": f"At {price['ytm_pct']:.2f}% a year the {words.in_words(count)} payments of "
               f"{longest} are worth PLN {dirty}. When the yield goes up, the price goes down.",
        "dmac": f"{longest} repays in {price['years_to_maturity']:.1f} years, but its duration is "
                f"{bond['macaulay_duration']:.2f}. The yearly coupons come earlier and pull the "
                "average down.",
        "dmod": f"{longest}: {bond['macaulay_duration']:.2f} / {1 + price['ytm_pct'] / 100:.4f} = "
                f"{bond['modified_duration']:.2f}. So a 1 pp rise takes about "
                f"{bond['modified_duration']:.1f}% off its price. The shortest bond, {shortest}, "
                f"loses only {risk.at[shortest, 'modified_duration']:.1f}%.",
        "conv": f"At +1 pp duration alone says I lose PLN {-up['from_duration']:,.0f}. Repriced in "
                f"full it’s {-up['change']:,.0f}. Convexity explains {up['from_convexity']:,.0f} "
                f"of the {gap:,} between them.",
        "dv01": f"The whole portfolio loses PLN {whole['position_dv01']:,.1f} per basis point. "
                f"{longest} alone loses PLN {bond['position_dv01']:,.1f}.",
        "share": f"share = {bond['position_dv01']:,.1f} / {whole['position_dv01']:,.1f} = "
                 f"{bond['dv01_share_pct']:.0f}% | {longest} is only "
                 f"{bond['value_share_pct']:.0f}% of the value, but it repays last and carries "
                 f"{bond['dv01_share_pct']:.0f}% of the risk.",
        "curve": f"I built it from {curve_bonds} bonds. One year pays {rates[1]:.2f}% and "
                 f"{words.in_words(last)} years {rates[last]:.2f}%.",
        "boot": f"s1 → s2 → … → s{curve_bonds} | I start with the shortest bond. When I "
                f"reach {longest}, its earlier payments already have rates, so only the last one "
                "is unknown.",
        "fwd": f"Two years at {rates[2]:.2f}% pay the same as one year at {rates[1]:.2f}% and the "
               f"next one at {tables['curve_yearly'].at[2, 'forward_pct']:.2f}%.",
        "bp": "In March 2026 the Polish 10-year yield "
              f"rose by {march['polish_change_bp']:.0f} bp, so by "
              f"{march['polish_change_bp'] / 100:.2f} pp.",
        "spread": f"It widened by {march['spread_change_bp']:.0f} bp in March 2026. Part of it is "
                  "credit risk, and part comes from the currency and different interest rates.",
        "par": f"{longest} costs {clean}, so it has {1000 - price['clean_price']:,.2f} to climb. "
               f"{above} costs {prices.at[above, 'clean_price']:,.2f} and slowly loses the extra.",
        "roll": f"s{last} = {rates[last]:.2f}% → s{last - 1} = {rates[last - 1]:.2f}% | "
                f"In my portfolio it’s worth PLN {worth:,.0f} a year, {roll_down:.1f}% of the "
                "value, as long as the curve doesn’t move.",
        "ret": f"{coupons:.1f}% from coupons, {pull_to_par:.1f}% because prices drift towards "
               f"1,000, and {roll_down:.1f}% because a shorter bond gets a lower yield.",
        "be": f"For the portfolio {room.at[WHOLE, 'ytm_pct']:.2f} / "
              f"{room.at[WHOLE, 'modified_duration_after']:.2f} is about "
              f"{room.at[WHOLE, 'break_even_pp']:.1f} pp, and "
              f"{room.at[WHOLE, 'full_break_even_pp']:.2f} when repriced in full. {longest} has "
              f"room for only {room.at[longest, 'full_break_even_pp']:.1f} pp.",
        "var": f"VaR = {words.ordinal(int(month['worst']))} worst of {month['windows']:,.0f} | "
               f"It’s PLN {month['var']:,.0f}, or {month['var_pct']:.1f}% of the portfolio. It "
               "says nothing about how bad the other five months get.",
        "es": f"ES = average of the {month['worst']:.0f} worst | VaR is PLN {month['var']:,.0f}, "
              f"the mildest of these {month['worst']:.0f} months. Their average is "
              f"PLN {month['es']:,.0f}.",
        "bt": f"expected = {tested.at['all days', 'days']:,} × 13 / 251 ≈ "
              f"{tested.at['all days', 'expected']:.0f} | "
              f"The VaR failed on {tested.at['all days', 'exceedances']} days. Of those, "
              f"{words.in_words(failed.max())} were in {failed.idxmax()} and only "
              f"{words.in_words(failed.min())} in {failed.idxmin()}.",
        "rho": f"With 52 weeks of data, anything between −{band:.2f} and +{band:.2f} could be "
               f"chance. Only {words.listed(stand_out)} stand out.",
        "pl": f"From {words.period(dates['valuation day'], dates['later fixing'])} the portfolio "
              f"earned PLN {amount['actual result']:,.0f}. My model missed "
              f"PLN {abs(amount['unexplained']):,.0f}, less than {np.floor(share) + 1:.0f}%. No "
              "coupon was paid in that time, so the first part is accrued interest.",
    }


def bond_after_a_year(built):
    last = len(built.tables["curve_yearly"])
    return (f"After a year {words.bond_of(last)} is {words.bond_of(last - 1)}. The curve slopes up, "
            "so its yield falls and its price rises.")


def test_examples_in_the_panel(built):
    expected = examples_in_the_panel(built)
    panel = {
        term: " | ".join(text for names, text in built.page.texts if f"term-{term}" in names)
        for term in expected
    }
    assert {term: panel[term] for term in expected if expected[term] not in panel[term]} == {}
    assert len(expected) == 22
    assert bond_after_a_year(built) in panel["roll"]


def captions_of_the_drawings(built):
    """Captions with a name, a date or a number."""
    bonds, facts = by_maturity(built), built.tables["summary"]["date"]
    longest, last = bonds.index[-1], len(built.tables["curve_yearly"])
    balance = built.tables["risk"].at[longest, "macaulay_duration"]
    actual = built.tables["explain"].at["actual result", "amount"]
    return {
        "cap-coupon": f"What one {longest} still pays, in PLN",
        "cap-dirty": f"{longest} on {words.day(facts['valuation day'])}, in PLN",
        "cap-ytm": f"Price of {longest} for each yield",
        "cap-dmac": f"Payments of {longest} balance at {balance:.2f} years",
        "cap-share": f"{words.in_words(len(bonds)).capitalize()} bonds: share of value and of risk",
        "cap-roll": f"My curve: {last} years today, {last - 1} years next year",
        "cap-pl": f"One real month: PLN {actual:,.0f}",
        # This drawing must not look like real data, because it is not.
        "cap-rho": "What the number looks like. The points are made up.",
    }


def test_captions_of_the_drawings(built):
    captions = {
        name: text for names, text in built.page.texts for name in names if name.startswith("cap-")
    }
    expected = captions_of_the_drawings(built)
    assert {name: captions[name] for name in expected} == expected


def table_of_bonds(built):
    """Every row of the table on Overview, from the shortest bond to the longest one."""
    risk, prices = built.tables["risk"], built.tables["pricing"]
    results, payments = built.tables["scenarios_grid"].loc[1]["change"], built.tables["payments"]
    expected = []
    for series in by_maturity(built).index:
        bond, dates = risk.loc[series], payments[payments["series"] == series]["date"]
        expected += [
            series,
            f"{len(dates)} payments, the last one in {dates.max()[:4]}. "
            f"They balance at {bond['macaulay_duration']:.2f} years.",
            f"{prices.at[series, 'years_to_maturity']:.1f}",
            f"{bond['macaulay_duration']:.2f}", f"{bond['modified_duration']:.2f}",
            f"{bond['convexity']:.1f}", f"{bond['position_dv01']:,.1f}",
            f"{bond['dv01_share_pct']:.1f}%", f"−{-results[series]:,.0f}",
        ]
    whole = risk.loc[WHOLE]
    return expected, [
        "Portfolio", "now5 years10", f"{whole['modified_duration']:.2f}",
        f"{whole['convexity']:.1f}", f"{whole['position_dv01']:,.1f}", "100%",
        f"−{-results[WHOLE]:,.0f}",
    ]


def test_table_of_bonds(built):
    rows, footer = table_of_bonds(built)
    table = [text for text in built.page.texts if "tab-overview" in text[0]]
    assert [text for names, text in table if "tbody" in names] == rows
    marked = ["longest" in names for names, _ in table if "tbody" in names]
    assert marked == [False] * (len(rows) - 9) + [True] * 9  # only the last row
    assert [text for names, text in table if "tfoot" in names] == footer


def test_sizes_on_overview(built):
    """Points of the hill, circles of the payments and bars with the share of the risk."""
    def sizes(pattern):
        return [float(size) for size in re.findall(pattern, html_of(built, "overview"))]

    rates, bonds = built.tables["curve_yearly"]["spot_pct"], by_maturity(built).index
    scale = 216.8 / (rates.max() + 2)  # room for the highest rate two percentage points higher
    points = sizes(r'class="dot lift" style="left: [\d.]+%; top: ([\d.]+)px')
    assert points == pytest.approx([263.6 - scale * rate for rate in rates[::2]], abs=0.06)

    payments = built.tables["payments"].set_index("series").loc[bonds, "present_value"]
    circles = sizes(r'class="dot" style="left: [\d.]+%; top: [\d.]+px; width: ([\d.]+)px')
    assert circles == pytest.approx(19.2 * (payments / payments.max()) ** 0.5, abs=0.06)

    shares = built.tables["risk"].loc[bonds, "dv01_share_pct"]
    bars = sizes(r'<div class="bc"><div class="hp"><div style="width: ([\d.]+)%')
    assert bars == pytest.approx(100 * shares / shares.max(), abs=0.06)


def labels_of_the_drawings(built):
    """Everything written on the drawings in the panel, in the order of drawing."""
    tables, bonds = built.tables, by_maturity(built)
    shortest, *_, longest = bonds.index
    risk, prices = tables["risk"].loc[bonds.index], tables["pricing"].loc[bonds.index]
    price, bond, above = prices.loc[longest], risk.loc[longest], prices["clean_price"].idxmax()
    dates = tables["payments"].query("series == @longest")["date"]
    first_year, last_year = dates.min()[:4], dates.max()[:4]
    coupon = 10 * bonds.at[longest, "coupon_pct"]
    rates, last = tables["curve_yearly"]["spot_pct"], len(tables["curve_yearly"])
    rise = {name: f"{value:.0f}" for name, value in tables["spread"].iloc[0].items()}
    coupons, pull_to_par, roll_down = return_parts(built)
    month, worst = tables["var"].loc[MONTH], tables["var_results"]["result"].min()
    failed = single_years(tables["backtest_years"].loc["main"])["exceedances"]
    room = tables["break_even"].loc[bonds.index, "full_break_even_pp"]
    left = [f"{years:.1f}" for years in prices["years_to_maturity"]]

    def in_pairs(values, spec, captions):
        return list(chain.from_iterable(zip((format(x, spec) for x in values), captions)))

    return {
        "coupon": [f"{coupon:.2f}", f"{1000 + coupon:,.2f}", first_year, last_year,
                   f"{words.in_words(len(dates))} coupons and the principal"],
        "dirty": [f"Clean {price['clean_price']:,.2f}", f"accrued {price['accrued_interest']:,.2f}",
                  f"dirty {price['dirty_price']:,.2f}"],
        "ytm": [f"{price['dirty_price']:,.0f}", f"{price['ytm_pct']:.2f}%", "higher yield"],
        "dmac": [f"{bond['macaulay_duration']:.2f}", "now", last_year],
        "dmod": [f"{shortest} −{risk.at[shortest, 'modified_duration']:.1f}%",
                 f"{longest} −{bond['modified_duration']:.1f}%", "today", "+1 pp"],
        "conv": ["real price", "duration", "yields fall", "yields rise"],
        "dv01": in_pairs(risk["position_dv01"], ",.1f", left),
        "share": ["Value", "Risk (DV01)", f"{bond['value_share_pct']:.0f}%",
                  f"{bond['dv01_share_pct']:.0f}%"],
        "curve": [f"{rates[1]:.2f}%", f"{rates[last]:.2f}%", "1", str((1 + last) // 2),
                  f"{last} years"],
        "boot": ["next", "bond", "shortest bond first"],
        "fwd": [f"{rates[2]:.2f}% a year, for two years", f"{rates[1]:.2f}%",
                f"{tables['curve_yearly'].at[2, 'forward_pct']:.2f}%", "first year", "second year"],
        "bp": ["0", "1 pp", f"{rise['polish_change_bp']} bp", "1 bp = the gap between two lines"],
        "spread": [f"+{rise['bund_change_bp']}", rise["spread_change_bp"],
                   f"+{rise['polish_change_bp']}", "wider", "spread", "Germany", "Poland"],
        "par": [f"{above} {prices.at[above, 'clean_price']:,.0f}",
                f"{longest} {price['clean_price']:,.0f}", "1,000", last_year],
        "roll": [f"{rates[last]:.2f}%", f"{rates[last - 1]:.2f}%", "1 year", str(last - 1),
                 str(last)],
        "ret": [f"Coupons {coupons:.1f}", f"pull to par {pull_to_par:.1f}",
                f"roll-down {roll_down:.1f}"],
        "be": in_pairs(room, ".1f", left),
        "var": [f"95 lose less than {month['var']:,.0f}", "5 lose more"],
        "es": [f"VaR −{month['var'] / 1000:.1f}", f"ES −{month['es'] / 1000:.1f}",
               words.show(5 * np.floor(worst / 5000), ".0f"),
               words.show(5 - 5 * (month["var"] // 5000), ".0f")],
        "bt": in_pairs(failed, ".0f", [f"’{year[2:]}" for year in failed.index]),
        "rho": ["−1", "0", "+1"],
        "pl": ["interest", "par", "roll", "yields", "rest", "result",
               f"{abs(tables['explain'].at['unexplained', 'amount']):,.0f}"],
    }


def test_labels_of_the_drawings(built):
    expected = labels_of_the_drawings(built)
    drawn = {term: [] for term in expected}
    for names, text in built.page.texts:
        if "term" in names and "svg" in names:
            drawn[names[names.index("term") + 1].removeprefix("term-")].append(text)
    assert drawn == expected


def test_no_other_number_on_overview_in_the_panel_and_in_the_footer(built):
    """The tests above and below check every text with a result. A new one has to be added there.

    The other tabs have the same rule in ``test_tabs.check``.
    """
    rows, footer = table_of_bonds(built)
    left = built.tables["pricing"]["years_to_maturity"]
    march, shown_now = built.tables["spread"].iloc[0], slider_texts(built, 4)
    years = single_years(built.tables["equity_correlation"])["correlation"]
    in_words = [
        *sentences_on_overview(built), *descriptions_for_screen_readers(built),
        *examples_in_the_panel(built).values(), bond_after_a_year(built),
        *captions_of_the_drawings(built).values(),
    ]
    alone = {
        *rows, *footer, *chain.from_iterable(labels_of_the_drawings(built).values()),
        *shown_now.values(),
        *(f"{left[series]:.1f} years" for series in built.portfolio["series"]),
        f"{shown_now['shift']}{shown_now['total']}",  # the second one is for phones
        # the bars of March 2026 and of the correlation by year
        *(f"{march[name]:.0f}" for name in ("bund_change_bp", "spread_change_bp")),
        *(words.show(rho, "+.2f") for rho in years),
        *(year if place == 0 else f"’{year[2:]}" for place, year in enumerate(years.index)),
    }
    shown = [
        text for names, text in built.page.texts
        if "tab-overview" in names or not any(name.startswith("tab-") for name in names)
    ]
    assert len(shown) > 200
    assert [
        text for text in shown
        if numbers(text) and text not in alone and not any(text in one for one in in_words)
    ] == []


# --- The slider ----------------------------------------------------------------------------------


def slider_texts(built, position):
    """All texts that change with the slider, written once more. 4 is +1 pp."""
    grid, year = built.tables["scenarios_grid"], built.tables["returns_grid"]
    rates, show = built.tables["curve_yearly"]["spot_pct"], words.show

    def move(shift):
        if not shift:
            return "don’t move"
        way, unit = "rise" if shift > 0 else "fall", "point" if abs(shift) == 1 else "points"
        return f"{way} by {abs(shift):g} percentage {unit}"

    # Overview stops at 2 pp
    shift = max(-2, min(position / 4, 2))
    rows = grid.loc[shift]
    total, by_duration = (round(rows.at[WHOLE, name]) for name in ("change", "from_duration"))
    word = "gain" if total > 0 else "loss"
    shown = {
        "move": move(shift), "shift": f"{show(shift, '+.2f')} pp",
        "outcome": f"{'gains' if total > 0 else 'loses'} PLN {abs(total):,}" if total
        else "keeps its value",
        "title": f"The longer the bond, the larger the {word}" if total
        else "No change on any bond",
        "total": show(total, "+,"), "by_duration": show(by_duration, "+,"),
        "rest": show(total - by_duration, ","),
    }
    for series in built.portfolio["series"]:
        shown[f"{series}_change"] = show(rows.at[series, "change"], "+,.0f")
        shown[f"{series}_pct"] = f"{show(rows.at[series, 'change_pct'], '+.1f')}%"
    shown |= {f"hill_{one}": f"{rates[one] + shift:.2f}%" for one in rates.index[::2]}

    # Scenarios and One-year return go to 3 pp
    shift = position / 4
    whole, result = grid.loc[(shift, WHOLE)], round(year.at[shift, "result"])
    total, by_duration = round(whole["change"]), round(whole["from_duration"])
    earned = "lose" if result < 0 else "still earn" if shift > 0 else "earn"
    return shown | {
        "wide_shift": f"{show(shift, '+.2f')} pp", "wide_total": show(total, "+,"),
        "wide_by_duration": show(by_duration, "+,"), "wide_rest": show(total - by_duration, "+,"),
        "wide_pct": f"{show(whole['change_pct'], '+.2f')}%",
        "year_move": move(shift), "year_outcome": f"{earned} PLN {abs(result):,}",
        "year_total": show(result, "+,"),
        "year_change": show(year.at[shift, "yield_change"], "+,.0f"),
    }


def test_every_text_at_every_position_of_the_slider(built):
    for position, step in built.page.steps.items():
        shown = {name: text.replace("\u00a0", " ") for name, text in step["texts"].items()}
        assert shown == slider_texts(built, position)


def number(text):
    return float(text.replace("−", "-").replace(",", "").rstrip("% p"))


def test_overview_follows_the_slider_up_to_two_percentage_points(built):
    """All texts and bars of Overview. Beyond 2 pp it stays at its last position."""
    grid, rates = built.tables["scenarios_grid"], built.tables["curve_yearly"]["spot_pct"]
    longest_bar = grid.loc[-2:2].drop(index=WHOLE, level="series")["change"].abs().max()
    assert list(built.page.steps) == list(range(-12, 13))
    for position, step in built.page.steps.items():
        shift, shown = np.clip(position / 4, -2, 2), step["texts"]
        rows = grid.loc[shift]
        assert number(shown["shift"]) == shift
        assert number(shown["total"]) == round(rows.at[WHOLE, "change"])
        assert number(shown["by_duration"]) == round(rows.at[WHOLE, "from_duration"])
        assert number(shown["by_duration"]) + number(shown["rest"]) == number(shown["total"])
        for series in built.portfolio["series"]:
            change, share = rows.loc[series, ["change", "change_pct"]]
            assert number(shown[f"{series}_change"]) == round(change)
            assert number(shown[f"{series}_pct"]) == pytest.approx(share, abs=0.0501)
            width = 100 * abs(change) / longest_bar
            assert number(step["widths"][series]) == pytest.approx(width, abs=0.0501)
        for year in range(1, len(rates) + 1, 2):
            assert number(shown[f"hill_{year}"]) == pytest.approx(rates[year] + shift)


def test_scenarios_and_one_year_return_follow_the_slider(built):
    """The numbers at all 25 positions of the slider, from -3 to +3 pp."""
    whole = built.tables["scenarios_grid"].xs(WHOLE, level="series")
    year = built.tables["returns_grid"]
    for position, step in built.page.steps.items():
        shift, shown = position / 4, step["texts"]
        change, result = whole.loc[shift], year.at[shift, "result"]
        assert number(shown["wide_shift"]) == shift
        assert number(shown["wide_total"]) == round(change["change"])
        assert number(shown["wide_by_duration"]) == round(change["from_duration"])
        rest = round(change["change"]) - round(change["from_duration"])
        assert shown["wide_rest"] == ("0" if shift == 0 else f"+{rest:,}")  # it always helps me
        assert number(shown["wide_pct"]) == pytest.approx(change["change_pct"], abs=0.00501)
        assert number(shown["year_total"]) == round(result)
        assert number(shown["year_change"]) == round(year.at[shift, "yield_change"])


def test_page_opens_on_plus_one_percentage_point(built):
    step = built.page.steps[4]
    for name, text in re.findall(r'data-show="([^"]+)">([^<]*)<', built.html):
        assert text == step["texts"][name], name
    for name, width in re.findall(r'data-bar="([^"]+)" style="width: ([^"]+)"', built.html):
        assert width == step["widths"][name], name
    places = "; ".join(f"{name}: {place}" for name, place in step["places"].items())
    assert f'data-tone="{step["tone"]}" style="{places}"' in built.html
    now = [attributes["data-at"] for _, attributes, _ in built.page.elements
           if "now" in attributes.get("class", "").split()]
    assert now == ["4"]  # the black bar on One-year return

    sliders = [attributes for tag, attributes, _ in built.page.elements if tag == "input"]
    assert [slider["value"] for slider in sliders] == ["4"] * 4
    ends = [(slider["min"], slider["max"]) for slider in sliders]
    assert ends == [("-8", "8"), ("-8", "8"), ("-12", "12"), ("-12", "12")]
    # Without this the Back button brings back the old position of the slider, but not its numbers.
    assert [slider["autocomplete"] for slider in sliders] == ["off"] * 4


# --- From the input files to the page ------------------------------------------------------------


def test_all_gaps_are_filled(first):
    gaps = set()
    for path in [*dashboard.WEB.glob("*.html"), *dashboard.WEB.glob("*.css")]:
        gaps |= set(Template(path.read_text(encoding="utf-8")).get_identifiers())
    ready = texts.cell_texts(first.tables, first.portfolio)
    ready |= texts.other_texts(first.tables, first.portfolio)
    ready |= texts.tab_texts(first.tables, first.portfolio) | texts.later_texts(first.tables)
    assert ready.keys() <= gaps  # no text is prepared without a place on the page
    assert "$" not in "".join(first.page.sentences())
    with pytest.raises(KeyError, match="tone"):  # the first gap of the template
        dashboard.fill("page.html", {})


def test_command_calculates_everything_again(first, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dashboard, "load_inputs", invented.first_set)
    monkeypatch.setattr(pricing, "OUTPUT_DIR", tmp_path)
    for name in ("risk.csv", "dashboard.html"):
        (tmp_path / name).write_text("old results", encoding="utf-8")
    dashboard.main()
    assert (tmp_path / "dashboard.html").read_text(encoding="utf-8") == first.html
    assert len(list(tmp_path.glob("*.csv"))) == 29
    assert "29 tables" in capsys.readouterr().out
