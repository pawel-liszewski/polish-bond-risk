"""The finished file: no licensed data in it, nothing from outside, and no loose ends.

A test with ``built`` runs for both pages made from invented data and for the real one, if it is
available.
"""

import re
import subprocess
import sys
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bondrisk import dashboard, data, pricing, texts


def without_fonts(html):
    return re.sub(r"base64,[\w+/=]+", "", html)


# --- Licensed data -------------------------------------------------------------------------------


def licensed(built):
    """Market data that must not be anywhere in the file, as arrays of numbers.

    Yields published with the fixing are not here: with two decimal places they are too short to be
    recognised. ``test_page_does_not_read_licensed_columns`` takes care of them.
    """
    quotes = pd.concat([built.inputs["quotes"], built.inputs["new_quotes"]])
    others = quotes[~quotes["series"].isin(built.portfolio["series"])]
    percent, priced = others[["bid", "ask", "clean_price"]].to_numpy(), pricing.price_table(others)
    curve, yearly, equity = (
        pd.read_csv(built.folder / name) for name in ("curve.csv", "curve_yearly.csv", "equity.csv")
    )
    groups = {
        "prices of other bonds in percent": percent,
        "prices of other bonds in PLN": np.append(10 * percent, priced["dirty_price"]),
        "yields of other bonds": priced["ytm_pct"],
        "daily rates of Yield Cartography": built.inputs["yields_pl"][data.PL_TENORS],
        "closes of WIG20": built.inputs["wig20"]["close"],
        "weekly changes of WIG20": equity["wig20_pct"],
        "exact points of the curve": curve["spot_pct"],
        "exact yearly rates and the reference curve": yearly.drop(columns="years"),
    }
    return {name: np.ravel(values)[~np.isnan(np.ravel(values))] for name, values in groups.items()}


def found(html, values):
    """Numbers from the whole file, also from drawings and scripts, that agree with licensed ones.

    A number agrees if a licensed one rounds to it. Only numbers with at least four digits count,
    because shorter ones would often agree by chance. Numbers with one decimal place are positions
    on drawings, unless they are as large as a price in PLN.
    """
    agree = set()
    for number in set(re.findall(r"\d+(?:,\d{3})*\.\d+", without_fonts(html))):
        whole, decimals = number.replace(",", "").split(".")
        value, step = float(f"{whole}.{decimals}"), 10.0 ** -len(decimals)
        if len((whole + decimals).lstrip("0")) >= 4 and (len(decimals) > 1 or value > 800):
            if (np.abs(np.abs(values) - value) <= step / 2 + 1e-9).any():
                agree.add(number)
    return agree


def test_no_licensed_data_in_the_file(built):
    # A price of a bond I hold can be the same as a price of another one.
    held = built.tables["pricing"].loc[built.portfolio["series"], ["clean_price", "dirty_price"]]
    ours = {f"{price:,.2f}" for price in np.ravel(held)}
    agree = {name: found(built.html, values) - ours for name, values in licensed(built).items()}
    assert agree == dict.fromkeys(agree, set())
    others = set(built.inputs["quotes"]["series"]) - set(built.portfolio["series"])
    assert [series for series in others if series in without_fonts(built.html)] == []
    assert re.findall(r"\d{4}-\d{2}-\d{2}", without_fonts(built.html)) == []  # no daily data at all


@pytest.mark.parametrize("hiding_place", [
    "<p>It costs {} today.</p>",
    '<path d="M12 {} L40 60"></path>',
    '<script>{{"values":[{}]}}</script>',
])
def test_licensed_data_would_be_found(first, hiding_place):
    for name, values in licensed(first).items():
        value = max(values, key=lambda value: len(str(value)))  # the one with the most digits
        page = first.html.replace("</body>", f"{hiding_place.format(value)}</body>")
        assert found(page, values), name


def test_rounded_licensed_data_would_be_found_too():
    page = "987.50, 1,987.46 and 4.123, but not 98.7 or 4.12"
    assert found(page, np.array([987.5, -1987.4567, 4.1234])) == {"987.50", "1,987.46", "4.123"}


def test_page_does_not_read_licensed_columns(first):
    read = dashboard.PAGE_TABLES
    assert {name: list(table.columns) for name, table in first.tables.items()} == {
        name: columns for name, (_, columns) in read.items()
    }
    assert "curve" not in read
    # Only the correlation of the weeks and averages of WIG20, never a change in a single week.
    assert read["equity"] == ([], ["date", "rolling_correlation"])
    columns = set(chain.from_iterable([*rows, *others] for rows, others in read.values()))
    assert columns.isdisjoint({
        "fixing_yield_pct", "reference_pct", "difference_bp", "wig20_pct", "spread_before_bp",
        "spread_after_bp",
    })


def test_curve_has_only_whole_years_and_two_decimal_places(built):
    rates = built.tables["curve_yearly"]
    assert rates.index.tolist() == list(range(1, len(rates) + 1))
    assert rates.equals(rates.round(2))


# --- One complete file ---------------------------------------------------------------------------

PICTURE = Path(__file__).resolve().parent.parent / "docs" / "preview.png"  # of a link to the page
TABS = [
    "Overview", "Portfolio", "Yield curve", "Scenarios", "One-year return", "Risk",
    "Bonds vs stocks", "Checks",
]
TERMS = [
    "Coupon", "Dirty price", "Yield to maturity", "Macaulay duration", "Modified duration",
    "Convexity", "DV01", "Share of the risk", "Yield curve", "Bootstrapping", "Forward rate",
    "Basis point", "Spread to Bunds", "Pull to par", "Roll-down", "One-year return", "Break-even",
    "Value at Risk", "Expected shortfall", "Backtest", "Correlation", "P&L explain",
]


def test_page_says_that_bondspot_agreed_to_show_its_prices(built):
    # BondSpot agreed on 28 December 2026, and I promised to say so next to the prices
    text = " ".join(re.sub(r"<[^>]+>", " ", without_fonts(built.html)).split())
    note = "Bond prices come from BondSpot S.A. and are shown with the company’s consent."
    assert text.count(note) == 1
    assert "BondSpot S.A., prices shown with the company’s consent" in text


def test_file_needs_nothing_from_outside(built):
    page = built.page
    assert page.with_attribute("href") == ["https://github.com/pawel-liszewski/polish-bond-risk"]
    # Sites like LinkedIn read these two addresses to show a link. A browser doesn't open them.
    assert without_fonts(built.html).count("http") == 1 + len(preview(page, "url", "image"))
    assert page.with_attribute("src") == []
    tags = {tag for tag, *_ in page.elements}
    assert tags.isdisjoint({"link", "img", "iframe", "object", "embed"})
    assert "@import" not in page.style
    assert page.style.count("url(") == page.style.count("url(data:font/woff2;base64,") == 3
    assert re.findall(r"fetch|XMLHttp|import\b|WebSocket|sendBeacon", page.script) == []


def preview(page, *names):
    """Contents of the tags that LinkedIn and similar sites read to show a link to the page."""
    tags = {tag["property"]: tag["content"] for _, tag, _ in page.elements if "property" in tag}
    return [tags[f"og:{name}"] for name in names]


def test_link_to_the_page_has_a_picture(built):
    address = "https://pawel-liszewski.github.io/polish-bond-risk/"
    assert preview(built.page, "url", "image") == [address, f"{address}preview.png"]
    header = PICTURE.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    size = [int.from_bytes(header[start:start + 4], "big") for start in (16, 20)]
    assert size == [int(side) for side in preview(built.page, "image:width", "image:height")]
    assert size == [1200, 627]  # the smallest size that LinkedIn shows across the whole post


def test_picture_shows_the_numbers_of_the_page(real):
    # The picture is a separate file, so it has to be drawn again when one of these changes.
    shown = real.page.steps[4]["texts"]
    assert shown["move"].replace("\u00a0", " ") == "rise by 1 percentage point"
    assert shown["outcome"].replace("\u00a0", " ") == "loses PLN 21,984"
    assert [shown[f"{series}_pct"] for series in real.portfolio["series"]] == [
        "−1.3%", "−2.1%", "−2.7%", "−4.1%", "−5.3%", "−6.6%",
    ]


def test_tabs_and_terms(built):
    page = built.page
    assert "".join(text for names, text in page.texts if "tab" in names) == "".join(TABS)
    assert sum(name.startswith("tab-") for name in page.with_attribute("id")) == len(TABS)
    titles = [text for names, text in page.texts if "term" in names and "h2" in names]
    assert [title.split(" (")[0] for title in titles] == TERMS
    assert "".join(text for names, text in page.texts if "idx" in names) == "".join(TERMS)


def test_every_reference_has_its_target(built):
    page, ids = built.page, set(built.page.with_attribute("id"))
    assert len(ids) == len(page.with_attribute("id"))
    assert {f"tab-{name}" for name in page.with_attribute("data-tab")} <= ids
    assert {f"term-{name}" for name in page.with_attribute("data-start")} <= ids
    terms = {name for name in ids if name.startswith("term-")}
    assert {f"term-{name}" for name in page.with_attribute("data-term")} == terms
    assert set(page.with_attribute("for")) <= ids
    for step in page.steps.values():
        assert step["texts"].keys() == set(page.with_attribute("data-show"))
        assert step["widths"].keys() == set(page.with_attribute("data-bar"))
        assert set(page.with_attribute("data-says")) <= step["texts"].keys()
        # Every place of a marker is used by the stylesheet.
        assert all(f"var({name})" in page.style for name in step["places"])
    assert [int(position) for position in page.with_attribute("data-at")] == list(page.steps)


def test_cells_belong_to_the_headers_of_their_columns(built):
    """A click on a term marks its column, and on phones a header and its cells hide together."""
    tables = []
    for tag, attributes, around in built.page.elements:
        if tag == "table":
            tables.append([])
        elif tag == "tr":
            tables[-1].append(("tfoot" in around, []))
        elif tag in ("th", "td"):
            hidden = "hp" in attributes.get("class", "").split()
            tables[-1][-1][1].append((attributes.get("data-term"), hidden))
    assert len(tables) == 8
    for (_, header), *rows in tables:
        for in_footer, cells in rows:
            assert [hidden for _, hidden in cells] == [hidden for _, hidden in header]
            assert in_footer or cells == header  # a click does not mark the row with the totals


def test_every_chart_has_a_description(built):
    page = built.page
    with_text = set(chain.from_iterable(names for names, _ in page.texts))
    captions = []
    for tag, attributes, around in page.elements:
        if attributes.get("role") == "img":
            caption = attributes.get("aria-labelledby")
            assert attributes.get("aria-label") or caption in with_text
            if caption:
                assert caption.replace("cap-", "term-") in around  # its own caption
                captions.append(caption)
        elif tag == "svg":
            assert attributes["aria-hidden"] == "true"
    assert len(captions) == len(TERMS)
    spoken = [text for names, text in page.texts if "sr" in names]
    assert [text.split(":")[0] for text in spoken] == [
        "The curve today", "Correlation by year", "Result after a year by the move of the curve",
        "Correlation by year",
    ]


# --- Phones and narrow screens -------------------------------------------------------------------

UNITS = {"pp", "bp", "percentage", "basis"} | {
    f"{unit}{end}" for unit in ("year", "month", "week", "day") for end in ("", "s")
}


def apart(text):
    """Numbers divided from their unit, their month or from PLN by a space that can end a line."""
    parts = re.split("[ \n]+", text)
    return [
        f"{first} {second}" for first, second in zip(parts, parts[1:])
        if (first.strip("(") == "PLN" and re.match(r"[+−]?\d", second))
        or (first[-1:].isdigit() and (
            second.strip(".,:;)") in UNITS
            or second[:3] in "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        ))
    ]


def test_numbers_apart_from_units_would_be_found():
    text = "In 2 years, 20 November 2026, (PLN 5) and 1\npp, but 5 of 10, 16 bonds, PLN\u00a05"
    assert apart(text) == ["2 years,", "20 November", "(PLN 5)", "1 pp,"]


def test_no_line_ends_between_a_number_and_its_unit(built):
    page = built.page
    shown = [text for names, text in page.raw if not {"aria-label", "aria-valuetext"} & set(names)]
    assert [part for text in shown for part in apart(text)] == []
    assert sum(text.count("\u00a0") for text in shown) > 100
    for step in page.steps.values():
        assert [part for text in step["texts"].values() for part in apart(text)] == []
    # A hard space doesn't work in front of a button, so there the whole phrase is in one line.
    whole = re.findall(r'<span class="whole">\d+&nbsp;<button', built.html)
    assert len(whole) == built.html.count("&nbsp;<button") == 2
    assert ".whole { white-space: nowrap; }" in page.style


def test_menu_goes_under_the_name_of_the_page_up_to_1240_pixels(built):
    """Wider the header is one row that can't break, so the button never falls under the menu."""
    wide, narrow = without_fonts(built.page.style).split("@media (max-width: 1240px) {")
    assert ".bar { flex-wrap: wrap; }" in narrow.split("@media")[0]
    assert ".nav { order: 3;" in narrow.split("@media")[0]
    assert "flex-wrap" not in re.search(r"\.bar \{[^}]*\}", wide)[0]


def test_no_text_is_smaller_than_13_pixels(built):
    style = without_fonts(built.page.style)
    sizes = re.findall(r"font(?:-size)?: (?:\d+ )?(?:clamp\()?([\d.]+)px", style)
    sizes += re.findall(r'font-size="([\d.]+)"', built.html)
    assert len(sizes) > 50
    assert min(map(float, sizes)) == 13


def test_the_last_but_one_rate_can_hide_because_the_table_has_it(built):
    """On narrow screens there is no room for the caption of year 8 next to the one of year 9."""
    rates = built.tables["curve_yearly"]["spot_pct"]
    page = built.html.split('id="tab-curve"')[1]
    hidden = re.findall(r'<div class="spot beside[^>]*>([^<]+)<', page)
    assert hidden == [f"{rates.iloc[-2]:.2f}%"]
    assert f"<td data-term=\"curve\">{hidden[0]}</td>" in page


# --- The number of tests -------------------------------------------------------------------------


def test_there_are_at_least_as_many_tests_as_the_page_says(first):
    """The page says 450+ or a similar number. All tests are counted, also when only some run."""
    folder = Path(__file__).resolve().parent.parent
    listed = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=folder, capture_output=True, text=True, check=True,
    ).stdout
    count = int(re.search(r"(\d+) tests collected", listed)[1])
    said = next(text for names, text in first.page.texts if re.fullmatch(r"\d+\+", text))
    assert said == f"{texts.TESTS}+"
    assert texts.TESTS % 50 == 0
    assert count >= texts.TESTS
