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


@pytest.mark.parametrize(
    "text",
    [
        '"",SERIES,FLAGS\nunit,PROZENT,\n2020-12-30,-0.57,\n'
        "2021-01-04,-0.61,\n2021-01-05,.,No value available\n2021-01-06,-0.55,\n",
        '"";SERIES;FLAGS\n2020-12-30;-0,57;\n2021-01-04;-0,61;\n2021-01-05;.;\n2021-01-06;-0,55;\n',
    ],
    ids=["english", "german"],
)
def test_bundesbank_conversion(tmp_path, text):
    target = tmp_path / "yields_de.csv"
    data.convert_bundesbank(write(tmp_path / "source.csv", text), target)
    converted = data.load_yields(target, ["y10"])
    assert converted["date"].dt.strftime("%Y-%m-%d").tolist() == ["2021-01-04", "2021-01-06"]
    assert converted["y10"].tolist() == [-0.61, -0.55]


@pytest.mark.parametrize(
    "name, tenors", [("yields_pl.csv", data.PL_TENORS), ("yields_de.csv", ["y10"])]
)
def test_real_history_covers_the_simulation_period(name, tenors):
    frame = data.load_yields(local_file(name), tenors)
    assert frame["date"].min() <= pd.Timestamp("2021-01-08")
    march = frame[frame["date"].between("2026-02-27", "2026-03-31")]
    assert len(march) >= 21
    # 10-year yields rose sharply in March 2026: about 95 bp in Poland, 37 bp in Germany.
    move_bp = (march["y10"].iloc[-1] - march["y10"].iloc[0]) * 100
    expected = {"yields_pl.csv": 95, "yields_de.csv": 37}[name]
    assert move_bp == pytest.approx(expected, abs=10)


# --- Licence protection -------------------------------------------------------------


def test_licensed_files_are_not_tracked_by_git():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(
        ["git", "ls-files", "data", "output"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert set(result.stdout.split()) <= PUBLIC_FILES
