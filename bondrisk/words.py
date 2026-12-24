"""How numbers, counts and dates are written on the dashboard."""

import calendar
import re

import pandas as pd

WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve",
]

# What must stay in one line: PLN with its amount, and a number with its unit or its month
UNITS = [
    "pp", "bp", "percentage points?", "basis points?", "years?", "months?", "weeks?", "days?",
    *calendar.month_name[1:], *calendar.month_abbr[1:],
]
TOGETHER = re.compile(rf"(?<=\bPLN) (?=[+−]?\d)|(?<=\d) (?=(?:{'|'.join(UNITS)})\b)")
# Parts of a page that are not its text: styles and scripts with their contents, and all tags
NOT_TEXT = re.compile(r"(<(style|script)\b.*?</\2>|<[^>]*>)", re.DOTALL)


def show(value, spec):
    """A number as text, for example show(-1234.5, ",.1f") is "−1,234.5".

    spec: a format of Python, with ``+`` for numbers that always have a sign. A real minus sign
    takes the place of the hyphen, and a number that rounds to zero has no sign.
    """
    text = format(value, spec)
    if not text.strip("+-0.,"):
        text = text.lstrip("+-")
    return text.replace("-", "−")


def in_words(count):
    """A count as a word up to twelve and as digits above."""
    return WORDS[count] if 0 <= count < len(WORDS) else show(count, ",")


def times(count):
    """How many times: once, twice, five times."""
    return {1: "once", 2: "twice"}.get(count, f"{in_words(count)} times")


def ordinal(count):
    """A place in a row: 1st, 2nd, 3rd, 4th, 11th, 21st."""
    endings = {} if count % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}
    return f"{count:,}{endings.get(count % 10, 'th')}"


def bond_of(years):
    """A bond with this many years left: a 7-year bond, an 8-year bond."""
    return f"{'an' if years in (8, 11, 18) else 'a'} {years}-year bond"


def day(date, year=True):
    """A date as 5 March 2026, or 5 March without the year."""
    date = pd.Timestamp(date)
    return f"{date.day} {date:%B %Y}" if year else f"{date.day} {date:%B}"


def short_day(date):
    """A date for a table: 5 Mar 2026."""
    date = pd.Timestamp(date)
    return f"{date.day} {date:%b %Y}"


def period(start, end):
    """A period as 5 March to 10 April 2026. The first year is written only if it differs."""
    same_year = str(start)[:4] == str(end)[:4]
    return f"{day(start, year=not same_year)} to {day(end)}"


def months(start, end):
    """Months of a period: June 2022, Oct to Nov 2021, or Dec 2022 to Jan 2023."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if (start.year, start.month) == (end.year, end.month):
        return f"{start:%B %Y}"
    return f"{start:{'%b' if start.year == end.year else '%b %Y'}} to {end:%b %Y}"


def listed(names):
    """Names in one phrase: A, or A and B, or A, B and C."""
    *first, last = names
    return f"{', '.join(first)} and {last}" if first else last


def keep_together(page):
    """A page with hard spaces, so a line never ends between a number and its unit.

    PLN 5 and 1 pp and 20 May stay in one line. Styles, scripts and tags don't change,
    so descriptions for screen readers keep their ordinary spaces.
    """
    text, last = "", 0
    for skipped in NOT_TEXT.finditer(page):
        text += TOGETHER.sub("\u00a0", page[last:skipped.start()]) + skipped[0]
        last = skipped.end()
    return text + TOGETHER.sub("\u00a0", page[last:])
