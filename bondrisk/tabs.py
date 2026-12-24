"""Charts and tables for the tabs Portfolio, Yield curve, Scenarios and One-year return.

The rules are the same as in ``charts``: every function takes numbers from the finished tables and
returns a piece of the page, and the only arithmetic here turns a number into a position. Every
chart has a description for screen readers.

Classes and colours are explained in ``web/style.css``. Two of them are used in many places: ``hp``
is hidden on phones, and ``phone`` is a shorter text shown only there.
"""

import numpy as np

from bondrisk.charts import GAIN, INK, LOSS, MUTED, ON, line, place, shape
from bondrisk.words import in_words, show

STRETCHED = {"vector_effect": "non-scaling-stroke"}  # lines keep their width on a wide screen


def named(*classes):
    """The attribute with the names of the classes. Empty names are left out."""
    names = " ".join(name for name in classes if name)
    return f' class="{names}"' if names else ""


# --- Tables --------------------------------------------------------------------------------------

# Attributes of the cells after the name of the row, the same in every row of a table. data-term
# joins a column with the term in the panel that explains it.
HOLDINGS = [
    'data-term="coupon"', 'class="hp"', 'class="hp" data-term="par"', 'class="hp"',
    'data-term="dirty"', 'data-term="ytm"', 'class="hp"',
]
RATES = ['data-term="curve"', 'data-term="fwd"', 'class="with-bar"']
CHANGES = [
    'class="hp what"', 'class="with-bar"', 'class="hp"', 'class="hp" data-term="dmod"',
    'class="off"',
]
BREAK_EVENS = [
    'data-term="ytm"', 'class="hp" data-term="dmod"', 'class="hp"',
    'class="with-bar" data-term="be"',
]


UNCUT = 86.5  # percent of the column for the longest break-even that is not cut


def row(columns, name, cells, longest=False):
    """One row of a table. columns: one of the lists above, longest: whether the row is marked."""
    filled = "".join(
        f"<td {attributes}>{cell}</td>" for attributes, cell in zip(columns, cells, strict=True)
    )
    return f'<tr{named("longest" if longest else "")}><th scope="row">{name}</th>{filled}</tr>'


def bar(width, number, kind=""):
    """A bar and its number for one cell. width: in percent of the longest bar in the column.

    kind: gain or loss for the colour, or cut for a bar with a break in it.
    """
    return (
        f'<div{named("bc", kind)}><div class="hp"><div style="width: {place(width)}%"></div></div>'
        f"<div>{number}</div></div>"
    )


# --- Portfolio -----------------------------------------------------------------------------------

TALLEST = 226  # pixels for the year with the largest payment
NARROW = 12  # percent; on phones a smaller part of the bar has no room for its number


def yearly_payments(years):
    """What the portfolio pays in every year: principal in black, coupons in white on top of it.

    years: list of (year, coupons in PLN, principal in PLN, name of the bond that ends or "").
    """
    scale = TALLEST / max(coupons + principal for _, coupons, principal, _ in years)
    bars, spoken = "", []
    for year, coupons, principal, ending in years:
        total = coupons + principal
        bars += (
            f'<div><div class="paid"><span class="hp">{show(total, ",.0f")}</span>'
            f'<span class="phone">{show(total / 1000, ".0f")}k</span></div>'
            f'<div class="coupons" style="height: {place(scale * coupons)}px"></div>'
            f'<div class="principal" style="height: {place(scale * principal)}px">'
            f'<span class="hp">{ending}</span></div></div>'
        )
        spoken.append(f"{year} {show(total, ',.0f')}")
    return (
        f'<div class="yearly" role="img" aria-label="Payments by year, in PLN: '
        f'{", ".join(spoken)}.">{bars}</div>'
    )


def year_names(years):
    """The years under the bars, shorter on phones."""
    return "".join(
        f'<div><span class="hp">{year}</span><span class="phone">’{year % 100:02}</span></div>'
        for year in years
    )


def share_bar(title, shares, with_names):
    """One bar divided between the bonds, from the shortest bond to the longest one.

    title: start of the description, shares: in percent, keyed by the series, with_names: whether
    the names are written on the bar.
    """
    parts, spoken = "", []
    for series, share in shares.items():
        number = f"{show(share, '.1f')}%"
        name = f'<div class="hp name">{series}</div>' if with_names else ""
        kind = named("hp" if share < NARROW else "")
        parts += f'<div style="flex: {place(share)} 1 0">{name}<div{kind}>{number}</div></div>'
        spoken.append(f"{series} {number}")
    label = f"{title}: {', '.join(spoken)}."
    return f'<div class="shares" role="img" aria-label="{label}">{parts}</div>'


# --- Yield curve ---------------------------------------------------------------------------------

FLOOR, PEAK = 336, 309.55  # height of 0% on the drawing, and pixels for the highest forward rate


def kept(year, last, until):
    """Class of a caption that is hidden on phones, where only odd years and the last one fit.

    until: the last odd year with a caption, so that it does not touch the caption of the last year.
    """
    return "" if year == last or (year % 2 == 1 and year <= until) else "mid"


def curve_hill(rates, forwards):
    """Spot rates as a black hill, and behind it forward rates as white steps.

    rates, forwards: in percent, keyed by the year. The forward rate of year t is the step from
    t - 1 to t. The hill runs flat beyond both ends, because the field is wider than the page.
    """
    last, scale = max(rates), PEAK / max(forwards.values())
    hill = {year: FLOOR - scale * rate for year, rate in rates.items()}
    steps = {year: FLOOR - scale * rate for year, rate in forwards.items()}

    stairs = f"M100 {place(hill[1])}"
    stairs += "".join(f" V{place(steps[year])} H{100 * year}" for year in steps)
    points = [(-2400, hill[1]), *((100 * year, hill[year]) for year in hill)]
    points.append((100 * last + 2400, hill[last]))
    outline = "M" + " L".join(f"{place(x)} {place(y)}" for x, y in points)

    marks = ""
    for year, rate in rates.items():
        left = f"left: {place(100 * year / last)}%"
        kind = named("spot", "last" if year == last else "", kept(year, last, (last + 1) / 2))
        marks += (
            f'<div{kind} style="{left}; top: {place(hill[year] + 16)}px">{show(rate, ".2f")}%</div>'
            f'<div class="dot" style="{left}; top: {place(hill[year])}px"></div>'
        )
    for year, rate in forwards.items():
        marks += (
            f'<div class="forward" style="left: {place(100 * (year - 1) / last)}%; '
            f'width: {place(100 / last)}%; top: {place(steps[year] - 24)}px">'
            f'{show(rate, ".2f")}</div>'
        )
    return (
        f'<svg viewBox="0 0 {100 * last} {FLOOR}" preserveAspectRatio="none" role="img" '
        f'aria-label="Polish yield curve from {show(rates[1], ".2f")}% for one year to '
        f'{show(rates[last], ".2f")}% for {in_words(last)} years, with forward rates">'
        f'{shape("path", d=f"{stairs} V{FLOOR} H100 Z", fill="#ffffff")}'
        f'{shape("path", d=stairs, fill="none", stroke=ON, stroke_width=2, **STRETCHED)}'
        f'{shape("path", d=f"{outline} V700 H-2400 Z", fill=ON)}</svg>\n'
        f'<div aria-hidden="true">{marks}</div>'
    )


def curve_years(last):
    """The years under the hill, from 1 to the last one."""
    names = {1: "1 year", last: f"{last} years"}
    captions = ""
    for year in range(1, last + 1):
        kind = named("last" if year == last else "", kept(year, last, last - 2))
        captions += (
            f'<div{kind} style="left: {place(100 * year / last)}%">{names.get(year, year)}</div>'
        )
    return captions


# --- Charts with the slider: Scenarios and One-year return ---------------------------------------

END = 3  # pp, the end of the axis on both sides


def across(shift):
    """Place of a shift on the axis in percent of its width, exactly above the slider's knob."""
    return f"{100 * (shift + END) / (2 * END):.2f}%"


def zero_line(top, room, best, worst):
    """Height of the zero line, and pixels for PLN 1.

    The best result is drawn at ``top`` and the worst one ``room`` pixels lower.
    """
    scale = room / (best - worst)
    return top + scale * best, scale


def marker(shift):
    """Where the marker stands on both charts, as variables for the stylesheet.

    --at: place on the axis, --pull: how far the white box with the result moves to the left. It
    stays in the middle over the marker, and near the ends it keeps inside the page.
    """
    pull = "-50%"
    if abs(shift) > 2.25:
        pull = "-8px" if shift < 0 else "calc(-100% + 8px)"
    return {"--at": across(shift), "--pull": pull}


# Scenarios

GAIN_TOP, CHANGE_ROOM = 22.2, 305.2  # pixels: height of the largest gain, room for both lines


def change_heights(changes, by_duration):
    """Zero line and scale of the chart. The dashed line of duration goes lower than the colour."""
    return zero_line(GAIN_TOP, CHANGE_ROOM, max(changes.values()), min(by_duration.values()))


def change_marker(shift, changes, by_duration):
    """Variables for the dot on the line, --dot, and for the top of the white box, --box.

    For a rise in yields the box is at the top, and for a fall it hangs under the line.
    """
    zero, scale = change_heights(changes, by_duration)
    dot = zero - scale * changes[shift]
    return {"--dot": f"{place(dot)}px", "--box": f"{place(14 if shift > 0 else dot + 26)}px"}


def change_chart(changes, by_duration):
    """Result of the portfolio for every shift of the curve: the area is blue or red.

    changes: from the full valuation, by_duration: what duration alone says. Both are in PLN and
    keyed by the shift in pp. The second one is a straight line, so its two ends are enough.
    """
    zero, scale = change_heights(changes, by_duration)
    first, last = min(changes), max(changes)

    def points(amounts, shifts):
        return [(400 * (shift + END), zero - scale * amounts[shift]) for shift in shifts]

    def area(shifts, color):
        real = points(changes, shifts)
        outline = " L".join(f"{place(x)} {place(y)}" for x, y in real)
        ends = [place(real[0][0]), place(real[-1][0])]
        path = f"M{ends[0]} {place(zero)} L{outline} L{ends[1]} {place(zero)} Z"
        return shape("path", d=path, fill=color)

    return (
        '<svg viewBox="0 0 2400 330" preserveAspectRatio="none" role="img" aria-label="Result of '
        f'the portfolio for a change in yields from {show(first, "+.0f")} to '
        f'{show(last, "+.0f")} percentage points: from {show(changes[first], "+,.0f")} to '
        f'{show(changes[last], "+,.0f")}">'
        f"{area([shift for shift in changes if shift <= 0], GAIN)}"
        f"{area([shift for shift in changes if shift >= 0], LOSS)}"
        f"{line([(0, zero), (2400, zero)], ON, 1.5, **STRETCHED)}"
        f'{line(points(by_duration, [first, last]), ON, 2, stroke_dasharray="6 6", **STRETCHED)}'
        f"{line(points(changes, changes), ON, 3, **STRETCHED)}</svg>\n"
        f'<div class="gain-label" style="top: {place(zero - 32)}px">Gain</div>'
        f'<div class="loss-label" style="top: {place(zero + 8)}px">Loss</div>\n'
        f'<div class="hp duration-label" style="top: {place(zero + 30)}px">Dashed line: '
        '<button type="button" class="tb" data-term="dmod">duration</button> alone</div>'
    )


def curve_move(today, moved, lowest, highest, description):
    """The curve today and after its shape has changed. The area between them is red.

    today, moved: spot rates in percent for whole years, lowest, highest: ends of the scale, the
    same for both drawings, so the two moves can be compared.
    """
    def points(rates):
        across_years = np.linspace(0, 800, len(rates))
        scale = 80.1 / (highest - lowest)
        return [(x, 106.2 - scale * (rate - lowest)) for x, rate in zip(across_years, rates)]

    before, after = points(today), points(moved)
    outline = " L".join(f"{place(x)} {place(y)}" for x, y in [*after, *before[::-1]])
    return (
        '<svg viewBox="0 0 800 130" preserveAspectRatio="none" role="img" '
        f'aria-label="{description}">'
        f'{shape("path", d=f"M{outline} Z", fill=LOSS, opacity="0.22")}'
        f'{line(before, MUTED, 1.5, stroke_dasharray="5 5", **STRETCHED)}'
        f"{line(after, INK, 3, **STRETCHED)}</svg>"
    )


# One-year return

EARN_TOP, YEAR_ROOM = 85, 265.5  # pixels: height of the largest gain, room for gains and losses
STEM_TOP = 40  # the marker starts here, under the white box
TOO_CLOSE = 0.72  # pp, the marker would cover the caption of the zero


def year_marker(shift, results, zero_shift):
    """Variables for the height of the marker, --stem, and for the caption of the zero, --zero.

    The marker ends on top of its bar, or on the zero line if the result is a loss. The caption
    disappears when the marker is close to it.
    """
    zero, scale = zero_line(EARN_TOP, YEAR_ROOM, max(results.values()), min(results.values()))
    end = zero - scale * max(results[shift], 0)
    visible = abs(shift - zero_shift) > TOO_CLOSE
    return {"--stem": f"{place(end - STEM_TOP)}px", "--zero": "1" if visible else "0"}


def year_bars(results, zero_shift, start):
    """The result after a year for every position of the slider: blue is a gain, red is a loss.

    results: in PLN, keyed by the shift in pp, zero_shift: the shift with a zero result, start: the
    first position of the slider. The bar at the slider is black, and data-at tells the script of
    the page which one it is.
    """
    zero, scale = zero_line(EARN_TOP, YEAR_ROOM, max(results.values()), min(results.values()))
    bars, spoken = "", []
    for shift, amount in results.items():
        height = max(2, scale * abs(amount))
        kind = named("earned" if amount > 0 else "lost", "now" if shift == start else "")
        bars += (
            f'<div{kind} data-at="{4 * shift:.0f}" style="left: {across(shift)}; '
            f'top: {place(zero - height if amount > 0 else zero)}px; '
            f'height: {place(height)}px"></div>'
        )
        if shift == round(shift):
            name = f"{show(shift, '+.0f')} pp" if shift else "no move"
            spoken.append(f"{name} {show(amount, '+,.0f')}")
    left = f"left: {across(zero_shift)}"
    return (
        f'<p class="sr">Result after a year by the move of the curve: {", ".join(spoken)}.</p>\n'
        f'<div aria-hidden="true">{bars}<div class="ground-line" '
        f'style="top: {place(zero - 1)}px"></div>'
        f'<div class="hp zero-line" style="{left}; top: {place(zero - 64)}px"></div></div>\n'
        f'<div class="hp zero-label" style="{left}; top: {place(zero - 88)}px">'
        f'<strong>zero at about {show(zero_shift, "+.1f")} pp</strong></div>'
    )


def source_bar(coupons, pull_to_par, roll_down):
    """The one-year result for an unchanged curve as one bar with three parts, in PLN."""
    first, second, third = (show(part, ",.0f") for part in (coupons, pull_to_par, roll_down))
    total = coupons + pull_to_par + roll_down
    widths = [place(100 * part / total) for part in (coupons, pull_to_par, roll_down)]
    return (
        f'<div class="sources" role="img" aria-label="Coupons {first}, pull to par {second}, '
        f'roll-down {third}."><div style="flex: {widths[0]} 1 0">Coupons, {first}</div>'
        f'<div style="flex: {widths[1]} 1 0"></div><div style="flex: {widths[2]} 1 0"></div></div>'
    )
