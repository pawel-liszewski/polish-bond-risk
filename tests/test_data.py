"""Input files: loaders, checks and protection of licensed data."""

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from bondrisk import data

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

# Files allowed in the repository. Everything else in these folders stays local.
PUBLIC_FILES = {
    "data/SOURCES.md", "data/portfolio.csv", "data/yields_de.csv", "output/.gitkeep",
}


def local_file(name):
    """Path of a real input file; the test is skipped where the file is not available."""
    path = data.DATA_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not available here")
    return path


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# --- Portfolio ------------------------------------------------------------------


def test_portfolio_matches_the_decisions():
    portfolio = data.load_portfolio()
    assert len(portfolio) == 6
    assert (portfolio["quantity"] == 100).all()
    assert portfolio["series"].str.match(r"(PS|DS|WS)\d{4}$").all()
    # The series name contains the maturity month and year: WS0428 matures in 04.2028.
    assert (portfolio["maturity"].dt.strftime("%m%y") == portfolio["series"].str[2:]).all()


@pytest.mark.parametrize(
    "isin, valid",
    [
        ("US0378331005", True),
        ("US0378331006", False),  # wrong check digit
        ("PL000010761", False),  # too short
    ],
)
def test_isin_check(isin, valid):
    assert data.isin_is_valid(isin) is valid


def test_portfolio_rejects_missing_values(tmp_path):
    path = write(
        tmp_path / "portfolio.csv",
        "series,isin,coupon_pct,maturity,quantity\nWS0428,PL0000107611,,2028-04-25,100\n",
    )
    with pytest.raises(ValueError, match="missing"):
        data.load_portfolio(path)


# --- Quotes ---------------------------------------------------------------------


def test_sample_quotes_cover_the_portfolio():
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    data.check_portfolio_is_quoted(data.load_portfolio(), quotes)
    assert len(quotes) > len(data.load_portfolio())  # extra series for the curve


def test_portfolio_bond_without_a_matching_quote_is_rejected():
    portfolio = data.load_portfolio()
    quotes = data.load_quotes(FIXTURES / "quotes_sample.csv")
    with pytest.raises(ValueError, match="WS0428"):
        data.check_portfolio_is_quoted(portfolio, quotes[quotes["series"] != "WS0428"])
    quotes.loc[quotes["series"] == "DS0436", "coupon_pct"] = 5.0
    with pytest.raises(ValueError, match="DS0436"):
        data.check_portfolio_is_quoted(portfolio, quotes)


def test_quotes_reject_two_valuation_days(tmp_path):
    text = (FIXTURES / "quotes_sample.csv").read_text(encoding="utf-8")
    path = write(tmp_path / "quotes.csv", text.replace("2026-01-05", "2026-01-02", 1))
    with pytest.raises(ValueError, match="one valuation"):
        data.load_quotes(path)


def test_quotes_reject_a_matured_bond(tmp_path):
    text = (FIXTURES / "quotes_sample.csv").read_text(encoding="utf-8")
    path = write(tmp_path / "quotes.csv", text.replace("2027-07-25", "2025-07-25"))
    with pytest.raises(ValueError, match="matured"):
        data.load_quotes(path)


def test_real_quotes():
    quotes = data.load_quotes(local_file("quotes.csv"))
    data.check_portfolio_is_quoted(data.load_portfolio(), quotes)
    # All 18 fixed-coupon series of the fixing, so that the curve has no large gaps.
    assert len(quotes) == 18
    assert quotes["series"].str.match(r"(PS|DS|WS)\d{4}$").all()
    assert (quotes["maturity"].dt.strftime("%m%y") == quotes["series"].str[2:]).all()
    years = (quotes["maturity"] - quotes["settlement_date"]).dt.days.sort_values() / 365
    assert years.iloc[0] < 1
    assert years.diff().max() < 2
    # T+2 in business days
    expected = quotes["quote_date"] + pd.offsets.BusinessDay(2)
    assert (quotes["settlement_date"] == expected).all()


# --- Yield history ----------------------------------------------------------------


def history(dates, value=5.0):
    return pd.DataFrame({"date": pd.to_datetime(dates), "y10": value})


def test_history_checks():
    data.check_history(history(["2026-01-05", "2026-01-06", "2026-01-07"]))
    with pytest.raises(ValueError, match="gap"):
        data.check_history(history(["2026-01-05", "2026-01-15"]))
    with pytest.raises(ValueError, match="weekend"):
        data.check_history(history(["2026-01-09", "2026-01-10"]))
    with pytest.raises(ValueError, match="unique"):
        data.check_history(history(["2026-01-05", "2026-01-05"]))
    with pytest.raises(ValueError, match="outside"):
        data.check_history(history(["2026-01-05", "2026-01-06"], value=59.0))


def test_yield_cartography_conversion(tmp_path):
    target = tmp_path / "yields_pl.csv"
    data.convert_yield_cartography(FIXTURES / "yields_sample.json", target)
    converted = data.load_yields(target, data.PL_TENORS)
    expected = data.load_yields(FIXTURES / "yields_pl_sample.csv", data.PL_TENORS)
    pd.testing.assert_frame_equal(converted, expected)  # the 2020 row is dropped


def test_yield_of_a_single_bond():
    path = FIXTURES / "yields_sample.json"
    assert data.load_bond_yield("DS1035", "2026-01-05", path) == 7.2
    with pytest.raises(ValueError, match="no yield of WS0428 for 2026-01-05"):
        data.load_bond_yield("WS0428", "2026-01-05", path)
    with pytest.raises(ValueError, match="no curve for 2026-01-06"):
        data.load_bond_yield("DS1035", "2026-01-06", path)


def test_bonds_quoted_on_one_day():
    path = FIXTURES / "yields_sample.json"
    assert data.load_quoted_series("2026-01-05", path) == ["DS1034", "DS1035"]
    with pytest.raises(ValueError, match="no curve for 2026-01-06"):
        data.load_quoted_series("2026-01-06", path)


def test_select_days():
    frame = history(["2026-01-05", "2026-01-06", "2026-01-07"])
    frame["y10"] = [5.0, 5.1, 5.2]
    selected = data.select_days(frame, ["2026-01-07", "2026-01-05"])
    assert selected["y10"].tolist() == [5.2, 5.0]
    with pytest.raises(ValueError, match="2026-01-10"):
        data.select_days(frame, ["2026-01-05", "2026-01-10"])  # a Saturday


def test_shorter_history():
    frame = history(["2026-01-05", "2026-01-06", "2026-01-07"])
    left = data.drop_days(frame, ["2026-01-06"])["date"]
    assert left.dt.strftime("%Y-%m-%d").tolist() == ["2026-01-05", "2026-01-07"]
    with pytest.raises(ValueError, match="2026-01-10"):
        data.drop_days(frame, ["2026-01-10"])
    left = data.history_until(frame, "2026-01-06")["date"]
    assert left.dt.strftime("%Y-%m-%d").tolist() == ["2026-01-05", "2026-01-06"]


def test_tenor_years():
    assert data.tenor_years(data.PL_TENORS) == [1, 2, 5, 10]


def bundesbank_export(path, rows, series=data.BUND_SERIES):
    """Write a file in the layout of bbk.csv (UTF-8 with BOM, CRLF); the yields are invented."""
    lines = ["DATAFLOW,TIME_PERIOD,OBS_VALUE,BBK_ID,BBK_UNIT,OBS_STATUS"]
    lines += [f"BBK:BBSSY(1.0),{day},{value},{series},PROZENT," for day, value in rows]
    path.write_bytes("\r\n".join([*lines, ""]).encode("utf-8-sig"))
    return path


def test_bundesbank_conversion(tmp_path):
    rows = [
        ("2020-12-30", "-0.57"),  # before 2021, dropped
        ("2021-01-04", "-0.61"),
        ("2021-01-05", "."),  # no data
        ("2021-01-06", ""),  # older holidays are left empty in the real file
        ("2021-01-07", "-0.55"),
    ]
    target = tmp_path / "yields_de.csv"
    data.convert_bundesbank(bundesbank_export(tmp_path / "bbk.csv", rows), target)
    converted = data.load_yields(target, ["y10"])
    assert converted["date"].dt.strftime("%Y-%m-%d").tolist() == ["2021-01-04", "2021-01-07"]
    assert converted["y10"].tolist() == [-0.61, -0.55]


def test_bundesbank_rejects_another_series(tmp_path):
    source = bundesbank_export(tmp_path / "bbk.csv", [("2021-01-04", "1.0")], series="OTHER")
    with pytest.raises(ValueError, match="series"):
        data.convert_bundesbank(source, tmp_path / "yields_de.csv")


def test_bundesbank_rejects_another_layout(tmp_path):
    source = write(tmp_path / "bbk.csv", "date,value\n2021-01-04,1.0\n")
    with pytest.raises(ValueError, match="missing columns"):
        data.convert_bundesbank(source, tmp_path / "yields_de.csv")


@pytest.mark.parametrize(
    "name, tenors", [("yields_pl.csv", data.PL_TENORS), ("yields_de.csv", ["y10"])]
)
def test_real_history_covers_the_simulation_period(name, tenors):
    frame = data.load_yields(local_file(name), tenors)
    assert frame["date"].min() <= pd.Timestamp("2021-01-08")
    march = frame[frame["date"].between("2026-02-27", "2026-03-31")]
    assert len(march) >= 21
    # 10-year yields rose sharply between 27 February and 31 March 2026. Poland: about 95 bp
    # (the file has spot rates, so a few bp of difference are normal). Germany: 34 bp,
    # source: Deutsche Bundesbank, series BBSSY.D.REN.EUR.A630.000000WT1010.A.
    move_bp = (march["y10"].iloc[-1] - march["y10"].iloc[0]) * 100
    expected, tolerance = {"yields_pl.csv": (95, 5), "yields_de.csv": (34, 0.5)}[name]
    assert move_bp == pytest.approx(expected, abs=tolerance)


# --- WIG20 ----------------------------------------------------------------------------


def wig20_file(folder, *rows):
    """A file in the layout of wig20.csv; the closing values are invented."""
    return write(folder / "wig20.csv", "\n".join(["date,close", *rows, ""]))


def test_wig20_file(tmp_path):
    # A fall of 12% in one day is possible, so it is not an error.
    path = wig20_file(tmp_path, "2026-01-05,2000.5", "2026-01-07,1760.44")
    wig20 = data.load_wig20(path)
    assert wig20["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-01-05", "2026-01-07"]
    assert wig20["close"].tolist() == [2000.5, 1760.44]


@pytest.mark.parametrize(
    "rows, message",
    [
        (["2026-01-05,2000", "2026-01-06,0"], "positive"),
        (["2026-01-05,2000", "2026-01-06,200.05"], "moves by 90%"),  # a misplaced decimal point
        (["2026-01-05,2000", "2026-01-06,"], "missing"),
        (["2026-01-06,2000", "2026-01-05,2000"], "increasing"),
        (["2026-01-09,2000", "2026-01-10,2000"], "weekend"),
        (["2026-01-05,2000", "2026-01-15,2000"], "gap"),
    ],
)
def test_wrong_wig20_file_is_rejected(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        data.load_wig20(wig20_file(tmp_path, *rows))


def test_real_wig20_covers_the_yield_history():
    dates = data.load_wig20(local_file("wig20.csv"))["date"]
    assert dates.min() <= pd.Timestamp("2021-01-08")
    assert dates.max() >= pd.Timestamp("2026-11-20")


# --- Licence protection -------------------------------------------------------------


def test_licensed_files_are_not_tracked_by_git():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(
        ["git", "ls-files", "data", "output"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert set(result.stdout.split()) <= PUBLIC_FILES
