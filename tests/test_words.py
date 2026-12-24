"""Numbers, counts and dates as they are written on the dashboard."""

import pytest

from bondrisk import words


@pytest.mark.parametrize(("value", "spec", "text"), [
    (1234567.8, ",.0f", "1,234,568"),
    (-1234.5, ",.1f", "−1,234.5"),
    (12.3, "+.1f", "+12.3"),
    (-12.3, "+.1f", "−12.3"),
    (0.04, "+.1f", "0.0"),
    (-0.4, "+,.0f", "0"),
])
def test_number_has_a_real_minus_and_zero_has_no_sign(value, spec, text):
    assert words.show(value, spec) == text


def test_counts():
    assert [words.in_words(count) for count in (0, 1, 12, 13, 1500)] == [
        "zero", "one", "twelve", "13", "1,500",
    ]
    assert [words.times(count) for count in (1, 2, 3, 13)] == [
        "once", "twice", "three times", "13 times",
    ]
    places = (1, 2, 3, 4, 11, 12, 13, 21, 22, 111, 1003)
    assert [words.ordinal(count) for count in places] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "111th", "1,003rd",
    ]
    assert [words.bond_of(years) for years in (7, 8, 11, 18, 20)] == [
        "a 7-year bond", "an 8-year bond", "an 11-year bond", "an 18-year bond", "a 20-year bond",
    ]


def test_number_stays_with_its_unit():
    page = (
        '<style>a { b: 1 pp }</style><p title="1 pp">PLN 5 and PLN −5 for 2.5 pp, 20 May 2026.</p>'
        "<script>1 day</script>1 percentage point, 1,234 monthly changes, 5 of 10, 16 bonds, 9 years"
    )
    assert words.keep_together(page) == (
        '<style>a { b: 1 pp }</style><p title="1 pp">PLN~5 and PLN~−5 for 2.5~pp, 20~May 2026.</p>'
        "<script>1 day</script>1~percentage point, 1,234 monthly changes, 5 of 10, 16 bonds, 9~years"
    ).replace("~", "\u00a0")


def test_dates_and_lists():
    assert words.day("2026-03-05") == "5 March 2026"
    assert words.day("2026-03-05", year=False) == "5 March"
    assert words.short_day("2026-03-05") == "5 Mar 2026"
    assert words.period("2026-03-05", "2026-04-10") == "5 March to 10 April 2026"
    assert words.period("2025-12-30", "2026-01-28") == "30 December 2025 to 28 January 2026"
    assert words.months("2022-06-14", "2022-06-21") == "June 2022"
    assert words.months("2021-10-25", "2021-11-25") == "Oct to Nov 2021"
    assert words.months("2022-12-27", "2023-01-04") == "Dec 2022 to Jan 2023"
    assert words.months("2022-06-14", "2023-06-14") == "Jun 2022 to Jun 2023"
    assert words.listed(["A"]) == "A"
    assert words.listed(["A", "B"]) == "A and B"
    assert words.listed(["A", "B", "C"]) == "A, B and C"
