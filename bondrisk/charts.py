"""Drawings for the dashboard, written as plain SVG and HTML.

Every function takes numbers from the finished tables and returns a piece of the page. The only
arithmetic here turns a number into a position on the drawing. Colours are variables from
``web/style.css``, so the drawings follow the light and the dark theme.

The first part is for the Overview tab. There ``step`` is one position of the slider from
``texts.slider_steps``: the script of the page replaces its texts and widths when the slider moves.

The functions with ``draw_`` are for the terms in the panel, one for each term. A drawing in the
panel is 270 wide and 130 high and stretches to the width of the panel. Its caption is in
``web/terms.html``, and screen readers use the caption as the description.
"""

import numpy as np

from bondrisk.words import in_words, show

INK, MUTED, QUIET, MAIN = "var(--ink)", "var(--muted)", "var(--quiet)", "var(--main)"
ACCENT, ON, LOSS, GAIN = "var(--accent)", "var(--on)", "var(--loss)", "var(--gain)"
THIN, STRONG = "var(--line)", "var(--strong)"
DASHED = {"stroke_dasharray": "4 4"}

# Positions in every drawing of the panel
LEFT, WIDTH = 8, 254  # margin and the width that is left for the drawing
GROUND, UNDER = 104, 122  # height of the base line and of the captions under it


# --- Single shapes -------------------------------------------------------------------------------


def place(value):
    """A position with one decimal place: enough for the eye, too little to work out a price."""
    return f"{value:z.1f}".removesuffix(".0")  # z: no minus before a zero


def shape(name, content="", **attributes):
    """One SVG element. Numbers become positions, and stroke_width is written stroke-width."""
    written = " ".join(
        f'{key.replace("_", "-")}="{value if isinstance(value, str) else place(value)}"'
        for key, value in attributes.items()
    )
    return f"<{name} {written}>{content}</{name}>"


def rect(x, y, width, height, fill, radius=3):
    return shape("rect", x=x, y=y, width=width, height=height, rx=radius, fill=fill)


def circle(x, y, radius, fill, **more):
    return shape("circle", cx=x, cy=y, r=radius, fill=fill, **more)


def line(points, color, width=1, **more):
    path = "M" + " L".join(f"{place(x)} {place(y)}" for x, y in points)
    return shape("path", d=path, fill="none", stroke=color, stroke_width=width, **more)


def label(x, y, content, anchor="start", bold=False, color=None, **more):
    color = color or (INK if bold else MUTED)
    weight = "700" if bold else "500"
    return shape("text", content, x=x, y=y, text_anchor=anchor, font_weight=weight, fill=color,
                 **more)


def drawing(term, *shapes):
    """A drawing in the panel, described by its caption in ``web/terms.html``."""
    size = 'viewBox="0 0 270 130"'
    return f'<svg {size} role="img" aria-labelledby="cap-{term}">{"".join(shapes)}</svg>'


def between(values, bottom, top):
    """Heights on the drawing: the lowest value at ``bottom`` and the highest one at ``top``."""
    values = np.asarray(values, dtype=float)
    return bottom + (values - values.min()) / (values.max() - values.min()) * (top - bottom)


# --- Overview ------------------------------------------------------------------------------------

HILL_ZERO, HILL_TOP = 263.6, 46.8  # height of 0% and of the highest rate on the slider


def hill_scale(rates, reach):
    """Pixels for one percentage point. rates: in percent, reach: largest shift in pp."""
    return (HILL_ZERO - HILL_TOP) / (max(rates.values()) + reach)


def marked_years(rates):
    """Every second year of the curve has a dot on the hill and its rate above it."""
    return list(rates)[::2]


def hill(rates, reach, step):
    """The yield curve as a hill that the slider lifts, with the zero of the axis near its foot.

    rates: spot rates in percent keyed by the year, reach: the largest shift of the slider in pp.
    The dashed line stays at today's rates. It is drawn twice, black for the yellow field and yellow
    for the black hill. The hill runs flat beyond both ends, because the field is wider than the
    page.
    """
    first, last = min(rates), max(rates)
    heights = {year: HILL_ZERO - rate * hill_scale(rates, reach) for year, rate in rates.items()}
    across = {year: (year - first) / (last - first) for year in rates}
    points = [(-2400, heights[first])]
    points += [(800 * across[year], heights[year]) for year in rates]
    points += [(3200, heights[last])]
    outline = "M" + " L".join(f"{place(x)} {place(y)}" for x, y in points)
    body = shape("path", d=f"{outline} V700 H-2400 Z", fill="#17181c")
    today = {"stroke_dasharray": "7 7", "vector_effect": "non-scaling-stroke"}
    drawn = [
        line(points, "#17181c", 2, **today),
        f'<g class="lift">{body}</g>',
        line(points, "#ffd447", 2, stroke_dashoffset="7", **today),
    ]

    dots, labels, spoken, marked = [], [], [], marked_years(rates)
    for number, year in enumerate(marked):
        left = f"left: {place(100 * across[year])}%"
        years = "1 year" if year == 1 else f"{year} years"
        # Phones have room only for the ends and the middle.
        kind = {0: " first", len(marked) - 1: " last"}.get(number, " mid" if number % 2 else "")
        dots.append(f'<div class="dot lift" style="{left}; top: {place(heights[year])}px"></div>')
        labels.append(
            f'<div class="rate{kind}" style="{left}">{years}'
            f'<strong data-show="hill_{year}">{step["texts"][f"hill_{year}"]}</strong></div>'
        )
        spoken.append(f"{years} {show(rates[year], '.2f')}%")
    return (
        '<svg viewBox="0 0 800 284" preserveAspectRatio="none" aria-hidden="true">'
        f'{"".join(drawn)}</svg>\n<div aria-hidden="true">{"".join(dots + labels)}</div>\n'
        f'<p class="sr">The curve today: {", ".join(spoken)}. The slider moves all of it.</p>'
    )


def result_bar(series, step):
    """The bar with the gain or loss of one bond. Its colour comes from the page."""
    width = step["widths"][series]
    return f'<div class="grow" data-bar="{series}" style="width: {width}"></div>'


def result_text(name, step):
    """A text that changes with the slider."""
    return f'<span data-show="{name}">{step["texts"][name]}</span>'


def bond_bars(years, step):
    """A bar for every bond with its gain or loss. years: to maturity, keyed by the series."""
    return "\n".join(
        f'<div><div class="name"><strong>{series}</strong>{show(left, ".1f")} years</div>'
        f'<div class="track">{result_bar(series, step)}<div class="amount">'
        f'<strong>{result_text(f"{series}_change", step)}</strong>&ensp;'
        f'{result_text(f"{series}_pct", step)}</div></div></div>'
        for series, left in years.items()
    )


def payments(times, values, balance, largest, last_year):
    """Payments of one bond on an axis of ten years. The circles balance on the triangle.

    times: years to the payments, values: what they are worth today, balance: Macaulay duration,
    largest: the largest value in the whole table. The area of a circle grows with the value.
    """
    circles = ""
    for time, value in zip(times, values):
        size = 19.2 * (value / largest) ** 0.5
        circles += (
            f'<div class="dot" style="left: {place(10 * time)}%; top: {place(26 - size)}px; '
            f'width: {place(size)}px; height: {place(size)}px; '
            f'margin-left: {place(-size / 2)}px"></div>'
        )
    spoken = (
        f"{len(times)} payments, the last one in {last_year}. "
        f"They balance at {show(balance, '.2f')} years."
    )
    return (
        f'<div class="pay" role="img" aria-label="{spoken}">'
        f'<div class="beam" style="width: {place(10 * times[-1])}%"></div>{circles}'
        f'<div class="balance" style="left: {place(10 * balance)}%"></div></div>'
    )


def bond_row(series, drawn, cells, share, widest, longest, step):
    """One row of the table on Overview. The row of the longest bond has its own colour.

    drawn: ``payments`` of this bond, cells: years left, Macaulay duration, modified duration,
    convexity and DV01 as text, share: its share of the risk in percent, widest: the largest share.
    """
    years, macaulay, modified, convexity, dv01 = cells
    kind = ' class="longest"' if longest else ""
    return (
        f'<tr{kind}><th scope="row">{series}</th>'
        f'<td class="pays">{drawn}</td><td class="hp">{years}</td>'
        f'<td class="hp" data-term="dmac">{macaulay}</td><td data-term="dmod">{modified}</td>'
        f'<td class="hp" data-term="conv">{convexity}</td>'
        f'<td class="hp" data-term="dv01">{dv01}</td>'
        f'<td class="with-bar" data-term="share"><div class="bc"><div class="hp">'
        f'<div style="width: {place(100 * share / widest)}%"></div></div>'
        f'<div>{show(share, ".1f")}%</div></div></td>'
        f'<td class="hp with-bar"><div class="bc wide"><div class="hp">'
        f'{result_bar(series, step)}</div>'
        f'<div>{result_text(f"{series}_change", step)}</div></div></td></tr>'
    )


def march_split(bund, spread):
    """The rise in the Polish yield in bp, split into the German part and the wider spread."""
    bund, spread = show(bund, ".0f"), show(spread, ".0f")
    spoken = f"{bund} basis points in Germany too, {spread} in Poland only"
    return (
        f'<div class="split big" role="img" aria-label="{spoken}">'
        f'<div style="flex: {bund} 1 0">{bund}</div>'
        f'<div style="flex: {spread} 1 0">{spread}</div></div>'
    )


def correlation_bars(years, band, zero=93, scale=170):
    """Correlation with stocks for every year. The grey band is where it could be chance.

    years: list of (year, correlation, relation from ``equity.relation``), band: for one full year,
    zero, scale: height of the zero line and of a correlation of 1 in pixels, larger on Bonds vs
    stocks. Red is above the band, where bonds lose together with stocks, and blue is below it.
    A very strong correlation makes the scale smaller, so that its number stays on the drawing.
    """
    colors = {"positive": LOSS, "negative": GAIN}
    largest, smallest = (max(sign * rho for _, rho, _ in years) for sign in (1, -1))
    scale = min(scale, (zero - 6) / max(largest, 0.01), 0.65 * zero / max(smallest, 0.01))
    bars, captions, spoken = "", "", []
    for number, (year, rho, relation) in enumerate(years):
        height, written = scale * abs(rho), show(rho, "+.2f")
        top = zero - height if rho > 0 else zero + 1
        text_top = top - 20 if rho > 0 else top + height + 1
        bars += (
            f'<div><div class="{"up" if rho > 0 else "down"}" style="top: {place(top)}px; '
            f'height: {place(height)}px; background: {colors.get(relation, QUIET)}"></div>'
            f'<span style="top: {place(text_top)}px">{written}</span></div>'
        )
        captions += f"<div>{'’' + year[2:] if number else year}</div>"
        spoken.append(f"{year} {written}")
    edge = show(band, ".2f")
    return (
        f'<p class="sr">Correlation by year: {", ".join(spoken)}. '
        f"The grey band runs from −{edge} to +{edge}.</p>"
        f'<div class="rho" aria-hidden="true"><div class="band" style="top: '
        f'{place(zero - scale * band)}px; height: {place(2 * scale * band)}px"></div>'
        f'<div class="zero" style="top: {zero}px"></div>{bars}</div>'
        f'<div class="cap years" aria-hidden="true">{captions}</div>'
    )


# --- The panel: bonds ----------------------------------------------------------------------------


def draw_coupon(amounts, first_year, last_year):
    """All payments of one bond as boxes. amounts: in PLN, years: of the first and the last one."""
    step = WIDTH / len(amounts)
    boxes = [
        rect(LEFT + step * number, 46, step - 1, 30, QUIET, 2) for number in range(len(amounts) - 1)
    ]
    return drawing(
        "coupon", *boxes, rect(LEFT + WIDTH - step, 46, step - 1, 30, ACCENT, 2),
        label(20, 38, show(amounts[0], ",.2f")),
        label(262, 38, show(amounts[-1], ",.2f"), "end", bold=True),
        label(8, 96, first_year), label(262, 96, last_year, "end"),
        label(135, 120, f"{in_words(len(amounts))} coupons and the principal", "middle"),
    )


def draw_dirty(clean, accrued):
    """The dirty price as the clean price with accrued interest next to it."""
    room = WIDTH - 2
    width = room * clean / (clean + accrued)
    middle = LEFT + width + 2 + (room - width) / 2
    return drawing(
        "dirty", rect(LEFT, 42, width, 38, ACCENT),
        rect(LEFT + width + 2, 42, room - width, 38, INK, 1),
        label(20, 67, f"Clean {show(clean, ',.2f')}", bold=True, color=ON, font_size="15"),
        line([(middle, 40), (middle, 28)], MUTED),
        label(262, 22, f"accrued {show(accrued, ',.2f')}", "end"),
        line([(8, 92), (262, 92)], STRONG),
        label(262, 112, f"dirty {show(clean + accrued, ',.2f')}", "end", bold=True),
    )


def draw_ytm(yields, prices):
    """The price for many yields. The point in the middle is today."""
    across, heights = np.linspace(45.4, 261.4, len(yields)), between(prices, 85.6, 14.3)
    now = len(yields) // 2
    x, y = across[now], heights[now]
    return drawing(
        "ytm", line(zip(across, heights), INK, 3),
        line([(40, y), (x, y)], MUTED, 1.5, **DASHED),
        line([(x, y), (x, GROUND)], MUTED, 1.5, **DASHED),
        circle(x, y, 5.5, MAIN), line([(40, GROUND), (262, GROUND)], STRONG),
        label(36, y + 4, show(prices[now], ",.0f"), "end", bold=True),
        label(x, UNDER, f"{show(yields[now], '.2f')}%", "middle", bold=True),
        label(262, UNDER, "higher yield", "end"),
    )


def draw_dmac(times, values, balance, last_year):
    """Payments of one bond on a beam that balances on its Macaulay duration."""
    start, scale = 14, 231.7 / times[-1]
    circles = []
    for number, (time, value) in enumerate(zip(times, values)):
        radius = 15.6 * (value / max(values)) ** 0.5
        color = MAIN if number == len(times) - 1 else QUIET
        circles.append(circle(start + scale * time, 70 - radius, radius, color))
    x = start + scale * balance
    return drawing(
        "dmac", rect(10, 70, 239.7, 3, INK, 1), *circles,
        shape("path", d=f"M{place(x)} 74l9 15h-18z", fill=INK),
        label(x, 108, show(balance, ".2f"), "middle", bold=True),
        label(10, 92, "now"), label(253.7, 92, last_year, "end"),
    )


def draw_dmod(shortest, longest):
    """How far a rise of 1 pp takes the price down. Both are pairs: name and modified duration."""
    scale = 69 / longest[1]
    low, high = 24 + scale * longest[1], 24 + scale * shortest[1]
    return drawing(
        "dmod", line([(14, 22), (14, GROUND)], THIN), line([(150, 22), (150, GROUND)], THIN),
        line([(14, 24), (150, high)], QUIET, 3), line([(14, 24), (150, low)], MAIN, 4),
        circle(14, 24, 5, INK), circle(150, high, 4.5, QUIET), circle(150, low, 5.5, MAIN),
        label(160, high + 4, f"{shortest[0]} {show(-shortest[1], '.1f')}%"),
        label(160, low + 5, f"{longest[0]} {show(-longest[1], '.1f')}%", bold=True),
        label(14, 124, "today"), label(150, 124, "+1 pp", "middle"),
    )


def draw_conv():
    """A sketch without data: a curved price line next to the straight line of duration."""
    across = np.linspace(27, 243, 21)
    straight = 68 + 38 * (across - 135) / 108
    curved = straight - 17 * ((across - 135) / 108) ** 2
    real, tangent = list(zip(across, curved)), [(243, straight[-1]), (27, straight[0])]
    outline = " L".join(f"{place(x)} {place(y)}" for x, y in [*real, *tangent])
    return drawing(
        "conv", shape("path", d=f"M{outline} Z", fill=ACCENT, opacity="0.35"),
        line(tangent, MUTED, 1.5, stroke_dasharray="5 5"), line(real, INK, 3),
        circle(135, 68, 5.5, MAIN), label(262, 78, "real price", "end", bold=True),
        label(204, 113, "duration", "end"), label(20, 128, "yields fall"),
        label(250, 128, "yields rise", "end"),
    )


def draw_by_bond(term, values, years, spec, cut=None):
    """A bar for every bond, from the shortest to the longest, with its years left under it.

    cut: for every bond, whether its value is too large for the drawing. Such a bar has a break in
    it, and its number is still the real one.
    """
    cut = cut or [False] * len(values)
    tallest = max(value for value, too_large in zip(values, cut) if not too_large)
    room, step = (72.4 if any(cut) else 83.1), 258 / len(values)
    width, shapes = step - 10, []
    for number, (value, left, too_large) in enumerate(zip(values, years, cut)):
        x, longest = 10 + step * number, number == len(values) - 1
        height = 80 if too_large else room * value / tallest
        shapes += [
            rect(x, GROUND - height, width, height, ACCENT if longest else QUIET),
            label(x + width / 2, GROUND - height - 6, show(value, spec), "middle", longest, INK),
            label(x + width / 2, UNDER, show(left, ".1f"), "middle"),
        ]
        if too_large:
            across = f"l{place(width + 8)} -8"
            gap = f"M{place(x - 4)} 44{across}M{place(x - 4)} 50{across}"
            shapes.append(shape("path", d=gap, stroke="var(--raise)", stroke_width=3))
    return drawing(term, *shapes, line([(8, GROUND), (262, GROUND)], STRONG))


def draw_share(of_value, of_risk):
    """Two rows with the same bonds: shares of the value and of the risk in percent."""
    room = WIDTH - 2 - 2 * (len(of_value) - 1)
    shapes, last = [], []
    for y, shares in ((22, of_value), (84, of_risk)):
        x = LEFT
        for number, part in enumerate(shares):
            width = room * part / sum(shares)
            longest = number == len(shares) - 1
            shapes.append(rect(x, y, width, 28, ACCENT if longest else QUIET, 2))
            last = [*last, (x, x + width)] if longest else last
            x += width + 2
    (left, right), (left_risk, right_risk) = last
    joined = [(left, 52), (right, 52), (right_risk, 82), (left_risk, 82)]
    outline = " L".join(f"{place(x)} {y}" for x, y in joined)
    return drawing(
        "share", *shapes, shape("path", d=f"M{outline} Z", fill=ACCENT, opacity="0.3"),
        label(8, 16, "Value"), label(8, 128, "Risk (DV01)"),
        label((left + right) / 2, 41, f"{show(of_value[-1], '.0f')}%", "middle", True, ON),
        label((left_risk + right_risk) / 2, 103, f"{show(of_risk[-1], '.0f')}%", "middle", True,
              ON),
    )


# --- The panel: the curve ------------------------------------------------------------------------


def curve_points(rates):
    """Positions of the spot rates, keyed by the year."""
    years = list(rates)
    heights = between(list(rates.values()), 87.8, 26.5)
    return dict(zip(years, zip(between(years, 20, 248), heights)))


def draw_curve(rates):
    """Spot rates for whole years. rates: in percent, keyed by the year."""
    points = curve_points(rates)
    (first, start), *_, (last, end) = points.items()
    middle = (first + last) // 2
    area = " L".join(f"{place(x)} {place(y)}" for x, y in points.values())
    foot = f"L{place(end[0])} {GROUND} L{place(start[0])} {GROUND} Z"
    return drawing(
        "curve", shape("path", d=f"M{area} {foot}", fill=QUIET, opacity="0.3"),
        line(points.values(), INK, 3), circle(*start, 5.5, MAIN), circle(*end, 5.5, MAIN),
        label(34, start[1] + 4, f"{show(rates[first], '.2f')}%", bold=True),
        label(262, 14, f"{show(rates[last], '.2f')}%", "end", bold=True),
        line([(12, GROUND), (258, GROUND)], STRONG),
        label(20, UNDER, first, "middle"), label(points[middle][0], UNDER, middle, "middle"),
        label(248, UNDER, f"{last} years", "end"),
    )


def draw_boot():
    """A sketch without data: known points of the curve and the next bond that adds one more."""
    known = [(24, 82), (68, 64), (112, 52), (156, 43)]
    return drawing(
        "boot", *(circle(x, y, 6, INK) for x, y in known), line(known, INK, 2.5),
        line([(156, 43), (204, 34)], MUTED, 2, **DASHED),
        circle(204, 34, 8, ACCENT, stroke=INK, stroke_width=1.5),
        label(216, 30, "next"), label(216, 46, "bond"),
        line([(12, GROUND), (258, GROUND)], STRONG), label(12, UNDER, "shortest bond first"),
    )


def draw_fwd(two_years, first_year, second_year):
    """One loan for two years above two loans for one year each. Rates are in percent."""
    return drawing(
        "fwd", rect(8, 24, 254, 32, QUIET), rect(8, 72, 126, 32, QUIET),
        rect(136, 72, 126, 32, ACCENT),
        label(135, 45, f"{show(two_years, '.2f')}% a year, for two years", "middle", bold=True),
        label(71, 93, f"{show(first_year, '.2f')}%", "middle", bold=True),
        label(199, 93, f"{show(second_year, '.2f')}%", "middle", True, ON),
        label(71, UNDER, "first year", "middle"), label(199, UNDER, "second year", "middle"),
    )


def draw_bp(rise):
    """A ruler with 100 basis points, black up to the rise. rise: in bp."""
    rise = round(rise)
    ticks = []
    for number in range(101):
        top, color = (28 if number % 10 == 0 else 38), MAIN if number <= rise else QUIET
        ticks.append(rect(10 + 2.5 * number, top, 1.5, 62 - top, color, 0))
    return drawing(
        "bp", *ticks, label(10, 84, "0"), label(260, 84, "1 pp", "end"),
        label(10 + 2.5 * rise, 18, f"{rise} bp", "middle", bold=True),
        label(135, 112, "1 bp = the gap between two lines", "middle"),
    )


def draw_spread(bund, polish):
    """Rises in the German and the Polish yield in bp. The difference is the wider spread."""
    scale = 80.8 / polish
    low, high = GROUND - scale * bund, GROUND - scale * polish
    wider = round(polish) - round(bund)
    return drawing(
        "spread", rect(26, low, 58, GROUND - low, QUIET), rect(120, high, 58, GROUND - high, QUIET),
        rect(120, high, 58, low - high, ACCENT),
        line([(84, low), (178, low)], MUTED, 1.5, **DASHED),
        line([(8, GROUND), (262, GROUND)], STRONG),
        label(55, low - 6.8, show(bund, "+.0f"), "middle", bold=True),
        label(149, (low + high) / 2 + 5, show(wider, ".0f"), "middle", True, ON, font_size="17"),
        label(188, high + 6.8, show(polish, "+.0f"), bold=True),
        label(188, high + 34.8, "wider"), label(188, high + 50.8, "spread"),
        label(55, UNDER, "Germany", "middle"), label(149, UNDER, "Poland", "middle"),
    )


def draw_par(above, longest, last_year):
    """Clean prices until the last payment, if yields do not change.

    Both are (name, years, prices): a bond above its face value and the longest bond, below it.
    """
    across = 229.8 / longest[1][-1]
    scale = 44.1 / (longest[2][-1] - longest[2][0])

    def points(years, prices):
        return [(14 + across * year, 60 + scale * (prices[-1] - price))
                for year, price in zip(years, prices)]

    short, long = points(*above[1:]), points(*longest[1:])
    return drawing(
        "par", line([(14, 60), (262, 60)], MUTED, 1.5, **DASHED),
        line(short, QUIET, 3), line(long, MAIN, 3),
        circle(*short[-1], 5, QUIET), circle(*long[-1], 5.5, MAIN),
        label(20, 36, f"{above[0]} {show(above[2][0], ',.0f')}"),
        label(24, 118, f"{longest[0]} {show(longest[2][0], ',.0f')}", bold=True),
        label(262, 48, show(longest[2][-1], ",.0f"), "end", bold=True),
        label(262, 84, last_year, "end"),
    )


def draw_roll(rates):
    """The last whole year of the curve and the year before it. rates: as in ``draw_curve``."""
    points = curve_points(rates)
    *_, before, last = points
    return drawing(
        "roll", line(points.values(), QUIET, 3), line([points[before], points[last]], MAIN, 4),
        circle(*points[last], 5, "var(--raise)", stroke=MAIN, stroke_width=2.5),
        circle(*points[before], 6, MAIN),
        label(262, 14, f"{show(rates[last], '.2f')}%", "end"),
        label(points[before][0] - 4, points[before][1] + 20.2, f"{show(rates[before], '.2f')}%",
              "end", bold=True),
        line([(12, GROUND), (258, GROUND)], STRONG), label(20, UNDER, "1 year"),
        label(points[before][0], UNDER, before, "middle", bold=True),
        label(points[last][0], UNDER, last, "middle"),
    )


# --- The panel: results and risk -----------------------------------------------------------------


def draw_ret(coupons, pull_to_par, roll_down):
    """The one-year return in percent as one bar with three parts."""
    room, total = WIDTH - 6, coupons + pull_to_par + roll_down
    first, second, third = (room * part / total for part in (coupons, pull_to_par, roll_down))
    par_x, roll_x = LEFT + first + 2, LEFT + first + second + 4
    return drawing(
        "ret", rect(LEFT, 40, first, 40, ACCENT), rect(par_x, 40, second, 40, QUIET, 0),
        rect(roll_x, 40, third, 40, INK),
        label(18, 66, f"Coupons {show(coupons, '.1f')}", bold=True, color=ON, font_size="15"),
        line([(par_x + second / 2, 38), (par_x + second / 2, 26)], MUTED),
        label(par_x + second / 2 + 4, 20, f"pull to par {show(pull_to_par, '.1f')}", "end"),
        line([(roll_x + third / 2, 82), (roll_x + third / 2, 94)], MUTED),
        label(260, 110, f"roll-down {show(roll_down, '.1f')}", "end"),
    )


def draw_var(limit):
    """A hundred months, the worst five in red. limit: VaR 95% in PLN."""
    dots = [
        circle(16 + 12.5 * (month % 20), 22 + 15 * (month // 20), 4.6,
               LOSS if month >= 95 else QUIET)
        for month in range(100)
    ]
    return drawing(
        "var", *dots, label(10, 116, f"95 lose less than {show(limit, ',.0f')}"),
        label(262, 116, "5 lose more", "end", bold=True),
    )


BIN = 5000  # PLN, width of one bar in ``draw_es``


def draw_es(results, limit, average):
    """How many of the worst months ended in every range of 5,000 PLN.

    results: all simulated months in PLN, limit: VaR 95%, average: ES 95%. Only the counts are
    drawn, from the worst month to one bar beyond VaR. Red is worse than VaR.
    """
    low = int(np.floor(min(results) / BIN)) * BIN
    high = int(np.ceil(-limit / BIN)) * BIN + BIN
    counts, edges = np.histogram(results, bins=np.arange(low, high + 1, BIN))
    step, scale = WIDTH / len(counts), 71.3 / max(counts)

    def across(amount):
        return LEFT + (amount - low) / (high - low) * WIDTH

    bars = [
        rect(across(left), GROUND - scale * count, step - 1.5, scale * count,
             LOSS if left + BIN <= -limit else QUIET, 0)
        for left, count in zip(edges, counts)
    ]
    crossed = int(np.searchsorted(edges, -limit, side="right")) - 1  # the bar with VaR inside
    start, height = across(edges[crossed]), scale * counts[crossed]
    at_var, at_es = across(-limit), across(-average)
    return drawing(
        "es", *bars, rect(start, GROUND - height, at_var - start, height, LOSS, 0),
        line([(8, GROUND), (262, GROUND)], STRONG),
        line([(at_var, 20), (at_var, GROUND)], INK, 2),
        line([(at_es, 34), (at_es, GROUND)], MAIN, 3),
        label(at_var - 5, 18, f"VaR {show(-limit / 1000, '.1f')}", "end"),
        label(at_es - 7, 46, f"ES {show(-average / 1000, '.1f')}", "end", bold=True),
        label(8, UNDER, show(low / 1000, ".0f")),
        label(262, UNDER, show(high / 1000, ".0f"), "end"),
    )


def draw_bt(years):
    """Days with a loss larger than VaR in every year. Yellow is more than expected in that year.

    years: list of (year, days, expected days). The dashed line is the number of days expected in a
    full year, so the largest of the expected ones.
    """
    scale, step = 75.6 / max(days for _, days, _ in years), 250 / len(years)
    width, shapes = step - 12, []
    for number, (year, days, expected) in enumerate(years):
        x, height = 14 + step * number, scale * days
        shapes += [
            rect(x, GROUND - height, width, height, ACCENT if days > expected else QUIET),
            label(x + width / 2, GROUND - height - 6, days, "middle", bold=True,
                  style="paint-order: stroke; stroke: var(--raise); stroke-width: 4px"),
            label(x + width / 2, UNDER, f"’{year[2:]}", "middle"),
        ]
    level = GROUND - scale * max(expected for *_, expected in years)
    return drawing(
        "bt", *shapes, line([(8, GROUND), (262, GROUND)], STRONG),
        line([(8, level), (262, level)], MUTED, 1.5, stroke_dasharray="5 5"),
    )


# Heights of twelve invented weeks for a correlation of -1, 0 and +1
SKETCH = {
    "−1": (27.0, 33.6, 36.3, 43.8, 49.9, 52.2, 52.9, 59.3, 65.0, 75.2, 77.7, 85.3),
    "0": (79.2, 26.6, 34.4, 73.6, 45.9, 31.3, 80.5, 43.0, 74.6, 80.3, 30.6, 66.8),
    "+1": (79.7, 77.4, 69.2, 64.2, 61.9, 57.4, 50.4, 46.6, 43.7, 37.1, 27.2, 28.8),
}


def draw_rho():
    """A sketch with invented weeks: what a correlation of -1, 0 and +1 looks like."""
    shapes = []
    for number, (name, heights) in enumerate(SKETCH.items()):
        x = 12 + 88 * number
        shapes.append(shape("rect", x=x, y=14, width=70, height=78, fill="none", stroke=THIN))
        color = QUIET if name == "0" else MAIN
        shapes += [circle(x + 9.3 + 4.67 * week, y, 3, color) for week, y in enumerate(heights)]
        shapes.append(label(x + 35, 112, name, "middle", bold=True))
    return drawing("rho", *shapes)


def draw_pl(sources, unexplained, result):
    """The real result as stairs. sources: four amounts in PLN, the last one is the yield change."""
    parts = [*zip(("interest", "par", "roll", "yields"), sources), ("rest", unexplained)]
    levels = np.cumsum([0, *sources, unexplained])
    scale = 81.6 / levels.max()
    shapes = []
    for number, (name, _) in enumerate(parts):
        x, top = 10 + 43 * number, GROUND - scale * max(levels[number:number + 2])
        height = max(2, scale * abs(levels[number + 1] - levels[number]))
        color = {"yields": ACCENT, "rest": LOSS}.get(name, QUIET)
        shapes += [rect(x, top, 34, height, color, 2), label(x + 17, UNDER, name, "middle")]
    return drawing(
        "pl", *shapes, rect(226, GROUND - scale * result, 34, scale * result, INK, 2),
        label(243, UNDER, "result", "middle", bold=True),
        line([(8, GROUND), (262, GROUND)], STRONG),
        label(199, 14, show(abs(unexplained), ",.0f"), "middle", bold=True),
    )
