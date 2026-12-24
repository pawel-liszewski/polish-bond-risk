"""Load and check the input files. No financial calculations live here.

Run ``python -m bondrisk.data`` after downloading the source files by hand:
it converts them to the CSV files used by the project and checks every input.
"""

import json
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HISTORY_START = "2021-01-01"
MAX_GAP_DAYS = 7  # calendar days; the longest holiday break in the data is 6
YIELD_RANGE_PCT = (-2.0, 15.0)  # wide sanity limits, not a market view
MAX_INDEX_MOVE = 0.20  # in one day; a larger move is most likely a wrong number
PL_TENORS = ["y1", "y2", "y5", "y10"]
BUND_SERIES = "BBSSY.D.REN.EUR.A630.000000WT1010.A"  # current 10-year Bund, daily

PORTFOLIO_COLUMNS = ["series", "isin", "coupon_pct", "maturity", "quantity"]
QUOTE_COLUMNS = [
    "series", "coupon_pct", "maturity", "quote_date", "settlement_date",
    "bid", "ask", "clean_price", "fixing_yield_pct",
]


def _read_csv(path, columns, dates):
    """Read a CSV and make sure it has exactly the expected columns and no blanks."""
    frame = pd.read_csv(path)
    if list(frame.columns) != columns:
        raise ValueError(f"{path}: expected columns {columns}, got {list(frame.columns)}")
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{path}: file is empty or has missing values")
    for name in dates:
        frame[name] = pd.to_datetime(frame[name], format="%Y-%m-%d")
    return frame


def isin_is_valid(isin):
    """Check the ISIN format and its check digit (Luhn algorithm, letters as A=10 ... Z=35)."""
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", isin):
        return False
    digits = "".join(str(int(char, 36)) for char in isin)
    total = 0
    for position, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if position % 2 else 1)
        total += value // 10 + value % 10
    return total % 10 == 0


def load_portfolio(path=DATA_DIR / "portfolio.csv"):
    """Portfolio: one row per bond series with coupon (% of face), maturity and quantity."""
    frame = _read_csv(path, PORTFOLIO_COLUMNS, ["maturity"])
    if frame["series"].duplicated().any():
        raise ValueError(f"{path}: duplicated series")
    bad = [isin for isin in frame["isin"] if not isin_is_valid(isin)]
    if bad:
        raise ValueError(f"{path}: invalid ISIN {bad}")
    if (frame["coupon_pct"] <= 0).any() or (frame["quantity"] <= 0).any():
        raise ValueError(f"{path}: coupon and quantity must be positive")
    return frame


def load_quotes(path=DATA_DIR / "quotes.csv"):
    """Clean prices (% of face) of all fixed-coupon bonds on a single valuation day.

    The file covers more series than the portfolio: the extra ones are used only to build
    the yield curve, so each row also carries the coupon and maturity of the bond.
    """
    frame = _read_csv(path, QUOTE_COLUMNS, ["maturity", "quote_date", "settlement_date"])
    if frame["series"].duplicated().any():
        raise ValueError(f"{path}: duplicated series")
    if frame["quote_date"].nunique() != 1 or frame["settlement_date"].nunique() != 1:
        raise ValueError(f"{path}: all quotes must share one valuation and settlement date")
    if (frame["settlement_date"] <= frame["quote_date"]).any():
        raise ValueError(f"{path}: settlement must be after the valuation day")
    if (frame["maturity"] <= frame["settlement_date"]).any():
        raise ValueError(f"{path}: bond matured before settlement")
    if (frame["coupon_pct"] <= 0).any():
        raise ValueError(f"{path}: coupon must be positive")
    if not frame["clean_price"].between(frame["bid"], frame["ask"]).all():
        raise ValueError(f"{path}: price outside the bid-ask range")
    return frame


def check_portfolio_is_quoted(portfolio, quotes):
    """Raise ValueError unless every portfolio bond has a price and the same terms in both files."""
    terms = ["series", "coupon_pct", "maturity"]
    matched = portfolio[terms].merge(quotes[terms], on=terms)
    missing = sorted(set(portfolio["series"]) - set(matched["series"]))
    if missing:
        raise ValueError(f"no quote, or different coupon or maturity, for {missing}")


def check_dates(dates, name):
    """Raise ValueError unless the dates are trading days in order, without a long gap."""
    if not (dates.is_monotonic_increasing and dates.is_unique):
        raise ValueError(f"{name}: dates must be increasing and unique")
    if (dates.dt.day_of_week > 4).any():
        raise ValueError(f"{name}: contains weekend dates")
    longest = dates.diff().dt.days.max()
    if longest > MAX_GAP_DAYS:
        raise ValueError(f"{name}: gap of {longest:.0f} calendar days")


def check_history(frame, name="history"):
    """Raise ValueError if a daily yield history is not usable for the VaR simulation."""
    check_dates(frame["date"], name)
    values = frame.drop(columns="date")
    low, high = YIELD_RANGE_PCT
    if not values.apply(lambda column: column.between(low, high)).all().all():
        raise ValueError(f"{name}: yield outside {low} to {high} percent")


def load_yields(path, tenors):
    """Daily yields in percent, one column per tenor."""
    frame = _read_csv(path, ["date", *tenors], ["date"])
    check_history(frame, str(path))
    return frame


def load_wig20(path=DATA_DIR / "wig20.csv"):
    """Daily closing values of the WIG20 stock index in points."""
    frame = _read_csv(path, ["date", "close"], ["date"])
    check_dates(frame["date"], str(path))
    if (frame["close"] <= 0).any():
        raise ValueError(f"{path}: closing values must be positive")
    largest = frame["close"].pct_change().abs().max()
    if largest > MAX_INDEX_MOVE:
        raise ValueError(f"{path}: the index moves by {largest:.0%} in one day")
    return frame


def convert_yield_cartography(source, target):
    """Extract the daily zero-coupon table (``ts_daily``) from the site's yields.json."""
    table = json.loads(Path(source).read_text(encoding="utf-8"))["ts_daily"]
    frame = pd.DataFrame({name: table[name] for name in ["dates", *PL_TENORS]})
    frame = frame.rename(columns={"dates": "date"})
    frame = frame[frame["date"] >= HISTORY_START]
    frame.round(6).to_csv(target, index=False, lineterminator="\n")


def _load_snapshot(date, path):
    """One day of the ``snaps`` table in yields.json, which has the last day of every month."""
    day = f"{pd.Timestamp(date):%Y-%m-%d}"
    for snapshot in json.loads(Path(path).read_text(encoding="utf-8"))["snaps"]:
        if snapshot["date"] == day:
            return snapshot
    raise ValueError(f"{path}: no curve for {day}")


def load_reference_curve(date, path=DATA_DIR / "yields.json"):
    """Spot rates of the Yield Cartography curve on one day, in percent, indexed by maturity.

    Maturities are 0.25, 0.5 and 1 to 10 years. Used only to compare with our own curve.
    """
    snapshot = _load_snapshot(date, path)
    return pd.Series(snapshot["pl_curve"], index=snapshot["pl_tenors"])


def load_bond_yield(series, date, path=DATA_DIR / "yields.json"):
    """Yield to maturity of a single bond on one day, in percent, as published by the fixing."""
    for bond in _load_snapshot(date, path)["bonds"]:
        if bond["name"] == series:
            return bond["ytm"]
    raise ValueError(f"{path}: no yield of {series} for {pd.Timestamp(date):%Y-%m-%d}")


def load_quoted_series(date, path=DATA_DIR / "yields.json"):
    """Names of all bonds that were on the fixing on one day."""
    return [bond["name"] for bond in _load_snapshot(date, path)["bonds"]]


def select_days(history, days):
    """Rows of a daily history for the given days, in that order. A missing day is an error."""
    indexed = history.set_index("date")
    wanted = pd.to_datetime(list(days))
    missing = [f"{day:%Y-%m-%d}" for day in wanted.difference(indexed.index)]
    if missing:
        raise ValueError(f"no data for {missing}")
    return indexed.loc[wanted]


def drop_days(history, days):
    """A daily history without the given days. A missing day is an error."""
    return history[~history["date"].isin(select_days(history, days).index)]


def history_until(history, day):
    """A daily history up to the given day, including that day."""
    return history[history["date"] <= pd.Timestamp(day)]


def tenor_years(columns):
    """Maturities in years from the column names of a yield history: "y10" means 10 years."""
    return [int(name[1:]) for name in columns]


def convert_bundesbank(source, target):
    """Extract dates and 10-year Bund yields from the Bundesbank CSV export (bbk.csv).

    The export has one row per calendar day: the date is in TIME_PERIOD and the yield in
    percent in OBS_VALUE. Weekends and holidays have "." or an empty value and are skipped.
    """
    frame = pd.read_csv(source, encoding="utf-8-sig", na_values=["."])
    missing = {"BBK_ID", "TIME_PERIOD", "OBS_VALUE"} - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    if set(frame["BBK_ID"]) != {BUND_SERIES}:
        raise ValueError(f"{source}: expected only series {BUND_SERIES}")
    frame = frame[frame["OBS_VALUE"].notna() & (frame["TIME_PERIOD"] >= HISTORY_START)]
    result = pd.DataFrame({"date": frame["TIME_PERIOD"], "y10": frame["OBS_VALUE"].astype(float)})
    result.to_csv(target, index=False, lineterminator="\n")


def main():
    """Convert downloaded files (if present) and print a short check of every input."""
    if (DATA_DIR / "yields.json").exists():
        convert_yield_cartography(DATA_DIR / "yields.json", DATA_DIR / "yields_pl.csv")
    if (DATA_DIR / "bbk.csv").exists():
        convert_bundesbank(DATA_DIR / "bbk.csv", DATA_DIR / "yields_de.csv")

    inputs = {
        "portfolio.csv": load_portfolio,
        "quotes.csv": load_quotes,
        "yields_pl.csv": lambda path: load_yields(path, PL_TENORS),
        "yields_de.csv": lambda path: load_yields(path, ["y10"]),
        "wig20.csv": load_wig20,
    }
    for name, loader in inputs.items():
        path = DATA_DIR / name
        if not path.exists():
            print(f"{name}: MISSING, see data/SOURCES.md")
            continue
        frame = loader(path)
        period = ""
        if "date" in frame:
            period = f", {frame['date'].min():%Y-%m-%d} to {frame['date'].max():%Y-%m-%d}"
        print(f"{name}: OK, {len(frame)} rows{period}")

    if (DATA_DIR / "quotes.csv").exists():
        check_portfolio_is_quoted(load_portfolio(), load_quotes())
        print("every portfolio bond has a quote with matching coupon and maturity")


if __name__ == "__main__":
    main()
