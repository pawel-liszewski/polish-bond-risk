"""Shapes on the drawings are to scale. All numbers here are small enough to check by hand."""

import re

import pytest

from bondrisk import charts


def values(drawn, name):
    """All values of a style or of an attribute: from ``height: 12px`` and from height="12"."""
    return [float(value) for value in re.findall(rf'(?<![\w-]){name}(?:: |=")(-?[\d.]+)', drawn)]


def colors(drawn, name="fill"):
    """All colours by name, for example loss for var(--loss)."""
    return re.findall(rf'{name}(?:: |=")var\(--(\w+)\)', drawn)


# --- Overview ------------------------------------------------------------------------------------


def test_hill():
    # From 0% to the highest rate with the largest shift there are 216.8 pixels: 27.1 for 1 pp.
    rates = {1: 4.0, 2: 5.0, 3: 6.0}
    assert charts.hill_scale(rates, reach=2) == pytest.approx(27.1)
    drawn = charts.hill(rates, 2, {"texts": {"hill_1": "4.50%", "hill_3": "6.50%"}})
    assert values(drawn, "top") == [155.2, 101.0]  # 263.6 - 4 x 27.1 and 263.6 - 6 x 27.1
    assert values(drawn, "left") == [0, 100, 0, 100]  # dots, then rates for the 1st and 3rd year
    assert "The curve today: 1 year 4.00%, 3 years 6.00%." in drawn


def test_payments():
    drawn = charts.payments([1.0, 2.0], [25.0, 100.0], 1.8, 400.0, "2028")
    assert values(drawn, "width") == [20, 4.8, 9.6]  # four times the value, twice the width
    assert values(drawn, "left") == [10, 20, 18]  # two circles and the triangle, 10% is a year
    assert "2 payments, the last one in 2028. They balance at 1.80 years." in drawn


def test_correlation_bars():
    years = [
        ("2021", 0.5, "positive"), ("2022", -0.25, "negative"),
        ("2023", 0.1, "indistinguishable from zero"),
    ]
    drawn = charts.correlation_bars(years, band=0.2)
    assert values(drawn, "height") == [68, 85, 42.5, 17]  # 170 pixels for 1, the band goes first
    band, zero, *bars = values(drawn, "top")
    assert (band, zero) == (59, 93)
    assert bars == [8, -12, 94, 137.5, 76, 56]  # every bar and the number next to it
    assert colors(drawn, "background") == ["loss", "gain", "quiet"]
    assert "Correlation by year: 2021 +0.50, 2022 −0.25, 2023 +0.10." in drawn
    assert "The grey band runs from −0.20 to +0.20." in drawn


def test_correlation_bars_shrink_to_stay_on_the_drawing():
    # The zero line is at 93, so there are 87 pixels above it and 0.65 x 93 = 60.45 below it.
    drawn = charts.correlation_bars([("2021", 0.87, "positive")], band=0.2)
    assert values(drawn, "height") == [40, 87]  # 100 pixels for 1
    drawn = charts.correlation_bars([("2021", -0.6045, "negative")], band=0.2)
    assert values(drawn, "height") == [40, 60.5]


# --- The panel -----------------------------------------------------------------------------------


def test_bars_by_bond():
    drawn = charts.draw_by_bond("dv01", [10.0, 30.0, 50.0], [1.0, 2.0, 3.0], ".0f")
    assert values(drawn, "height") == [16.6, 49.9, 83.1]
    assert colors(drawn)[::3] == ["quiet", "quiet", "accent"]  # a bar has two captions


def test_too_large_value_has_a_broken_bar_and_its_real_number():
    cut = [True, False, False]
    drawn = charts.draw_by_bond("be", [99.0, 2.0, 1.0], [1.0, 2.0, 3.0], ".0f", cut)
    assert values(drawn, "height") == [80, 72.4, 36.2]
    assert ">99<" in drawn
    assert colors(drawn, "stroke") == ["raise", "strong"]  # one break and the base line


def test_shares():
    drawn = charts.draw_share([50.0, 30.0, 20.0], [10.0, 30.0, 60.0])
    assert values(drawn, "width") == [124, 74.4, 49.6, 24.8, 74.4, 148.8]  # 248 for 100%
    assert "20%" in drawn and "60%" in drawn


def test_parts_of_the_return():
    drawn = charts.draw_ret(5.0, 1.0, 2.0)
    assert values(drawn, "width") == [155, 31, 62]


def test_basis_points():
    drawn = charts.draw_bp(30.4)
    assert colors(drawn)[:101] == ["main"] * 31 + ["quiet"] * 70  # lines from 0 to 30, then grey


def test_spread():
    drawn = charts.draw_spread(30.0, 90.0)
    assert values(drawn, "height") == [26.9, 80.8, 53.9]  # Germany, Poland and the difference
    assert ">60<" in drawn


def test_prices_drift_to_the_face_value():
    above = ("ABOVE", [0.0, 1.0, 2.0], [1020.0, 1010.0, 1000.0])
    longest = ("LONG", [0.0, 2.0, 4.0], [900.0, 960.0, 1000.0])
    dashed, short, long = re.findall(r' d="([^"]+)"', charts.draw_par(above, longest, "2030"))
    assert dashed == "M14 60 L262 60"  # the face value
    assert short == "M14 51.2 L71.5 55.6 L128.9 60"  # above it, half as long
    assert long == "M14 104.1 L128.9 77.6 L243.8 60"


def test_worst_months():
    # Bars of 5,000 from -15,000 to 0: two, two and three months. VaR is inside the second one.
    results = [-12000, -11000, -7000, -6000, -4000, -3000, -2000, 8000]
    drawn = charts.draw_es(results, limit=6000.0, average=9000.0)
    assert values(drawn, "height") == [47.5, 47.5, 71.3, 47.5]
    assert colors(drawn)[:4] == ["loss", "quiet", "quiet", "loss"]
    assert values(drawn, "width")[3] == 67.7  # red from -10,000 to -6,000
    assert "VaR −6.0" in drawn and "ES −9.0" in drawn


def test_backtest():
    drawn = charts.draw_bt([("2021", 12, 13.0), ("2022", 18, 13.0), ("2023", 6, 5.0)])
    assert values(drawn, "height") == [50.4, 75.6, 25.2]
    assert colors(drawn)[::3][:3] == ["quiet", "accent", "accent"]  # more than expected that year


def test_stairs_of_the_real_result():
    drawn = charts.draw_pl([300.0, 100.0, 50.0, 500.0], -50.0, 900.0)
    assert values(drawn, "height") == [25.8, 8.6, 4.3, 42.9, 4.3, 77.3]  # 81.6 for 950
    tops = [float(y) for y in re.findall(r'<rect x="[^"]+" y="([^"]+)"', drawn)]
    assert tops == [78.2, 69.6, 65.3, 22.4, 22.4, 26.7]  # a negative rest goes down from the top
