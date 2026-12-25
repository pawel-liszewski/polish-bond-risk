"""Build the dashboard: ``python -m bondrisk.dashboard`` writes ``output/dashboard.html``.

1. ``calculate`` runs all modules, so old results never get on the page.
2. ``save`` writes every table to a CSV file in ``output/``.
3. ``read`` takes back only the columns listed in ``PAGE_TABLES``.
4. ``build`` fills the templates from ``web/`` with texts from ``texts.py`` and with charts from
   ``charts.py`` (Overview and the panel) and ``tabs.py`` (the other tabs).

The page is one file without calculations. Its script only switches between texts prepared here.
"""

import base64
import json
from pathlib import Path
from string import Template

import pandas as pd

from bondrisk import (
    charts, curve, data, equity, explain, pricing, returns, risk, scenarios, summary, tabs, texts,
    var,
)
from bondrisk.words import day, keep_together, short_day, show

WEB = Path(__file__).resolve().parent / "web"

# The tabs in the order of the menu: name in the address, name in the menu, term that opens first
TABS = [
    ("overview", "Overview", "dmod"),
    ("portfolio", "Portfolio", "dirty"),
    ("curve", "Yield curve", "curve"),
    ("scenarios", "Scenarios", "conv"),
    ("return", "One-year return", "be"),
    ("risk", "Risk", "var"),
    ("stocks", "Bonds vs stocks", "rho"),
    ("checks", "Checks", "pl"),
]

# The only tables and columns the page may use: columns that name a row, then columns with numbers.
# Prices and yields of bonds outside the portfolio, rates of Yield Cartography, values of WIG20 and
# its weekly changes are licensed. They are not on this list, so they cannot get on the page.
PAGE_TABLES = {
    "pricing": (
        ["series"],
        ["years_to_maturity", "clean_price", "accrued_interest", "dirty_price", "ytm_pct"],
    ),
    "payments": ([], ["series", "date", "years", "coupon", "principal", "present_value"]),
    "payments_yearly": (["year"], ["coupon", "principal", "total"]),
    "price_paths": ([], ["series", "line", "x", "price"]),
    "risk": (
        ["series"],
        ["value", "macaulay_duration", "modified_duration", "convexity", "position_dv01",
         "value_share_pct", "dv01_share_pct"],
    ),
    "break_even": (
        ["series"],
        ["ytm_pct", "modified_duration_after", "break_even_pp", "full_break_even_pp",
         "short_maturity"],
    ),
    "curve_yearly": (["years"], ["spot_pct", "forward_pct"]),
    "discounted": (["years"], ["present_value"]),
    "scenarios_grid": (
        ["shift_pp", "series"], ["change", "change_pct", "from_duration", "from_convexity"],
    ),
    "scenarios": (["scenario"], ["change", "change_pct", "estimate", "error"]),
    "spread": (["polish_yield"], ["polish_change_bp", "bund_change_bp", "spread_change_bp"]),
    "returns": (
        ["scenario"], ["value", "coupon", "pull_to_par", "roll_down", "result", "result_pct"],
    ),
    "returns_bonds": (["scenario", "series"], ["roll_down"]),
    "returns_grid": (["shift_pp"], ["yield_change", "result"]),
    "var": (["version", "level_pct"], ["windows", "worst", "var", "es", "var_pct"]),
    "var_periods": (["level_pct"], ["first_end", "last_end", "windows"]),
    "var_results": ([], ["result"]),
    "backtest_years": (["version", "period"], ["days", "exceedances", "expected"]),
    "equity": ([], ["date", "rolling_correlation"]),
    "equity_summary": (
        ["group"],
        ["weeks", "gains", "gains_pct", "mean_portfolio_pct", "mean_wig20_pct", "answer"],
    ),
    "equity_worst": ([], ["date", "portfolio_pct"]),
    "equity_correlation": (
        ["period"], ["last_week", "weeks", "correlation", "band", "relation"],
    ),
    "explain": (["item"], ["amount"]),
    "explain_bonds": (["series"], ["cash_coupon", "yield_change"]),
    "summary": (["item"], ["number", "date"]),
}


# --- Tables --------------------------------------------------------------------------------------


def load_inputs():
    """All input files, keyed by the arguments of ``calculate``."""
    quotes = data.load_quotes()
    return {
        "portfolio": data.load_portfolio(),
        "quotes": quotes,
        "new_quotes": data.load_quotes(explain.NEW_QUOTES),
        "yields_pl": data.load_yields(data.DATA_DIR / "yields_pl.csv", data.PL_TENORS),
        "yields_de": data.load_yields(data.DATA_DIR / "yields_de.csv", ["y10"]),
        "bond_yields": [
            data.load_bond_yield(scenarios.SPREAD_BOND, date) for date in scenarios.MARCH_2026
        ],
        "march_series": [data.load_quoted_series(date) for date in scenarios.MARCH_2026],
        "reference": data.load_reference_curve(quotes["quote_date"].iloc[0]),
        "wig20": data.load_wig20(),
    }


def calculate(
    portfolio, quotes, new_quotes, yields_pl, yields_de, bond_yields, march_series, reference,
    wig20,
):
    """Run all modules and return their tables, keyed by the name of the output file."""
    tables = {
        **pricing.report(portfolio, quotes),
        **risk.report(portfolio, quotes),
        **curve.report(quotes, reference),
        **scenarios.report(portfolio, quotes, yields_pl, yields_de, bond_yields),
        **returns.report(portfolio, quotes, yields_pl),
        **var.report(portfolio, quotes, yields_pl),
        **explain.report(portfolio, quotes, new_quotes, yields_pl),
        **equity.report(portfolio, quotes, wig20, yields_pl),
    }
    return tables | summary.report(portfolio, quotes, new_quotes, yields_pl, march_series, tables)


def save(tables, folder):
    """Write every table to a CSV file, with six decimal places."""
    folder.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.round(6).to_csv(folder / name, index=False, lineterminator="\n")


def read(folder):
    """Tables for the page from the saved files, keyed by the name of the file without ``.csv``.

    The curve is rounded to 0.01 pp. Exact rates would be enough to work out prices of the bonds
    from which it was built.
    """
    tables = {}
    for name, (row_names, columns) in PAGE_TABLES.items():
        table = pd.read_csv(folder / f"{name}.csv", usecols=[*row_names, *columns])
        tables[name] = table.set_index(row_names) if row_names else table
    tables["curve_yearly"] = tables["curve_yearly"].round(2)
    return tables


# --- Charts --------------------------------------------------------------------------------------


def overview_charts(tables, portfolio, step):
    """Charts of the Overview tab, keyed by the names of their gaps. step: of the slider."""
    bonds = texts.by_maturity(portfolio)
    held, priced = tables["risk"].loc[bonds], tables["pricing"].loc[bonds]
    payments, widest = tables["payments"], held["dv01_share_pct"].max()
    largest = payments["present_value"].max()

    rows = []
    for series in bonds:
        flows, measures = payments[payments["series"] == series], held.loc[series]
        drawn = charts.payments(
            flows["years"].tolist(), flows["present_value"].tolist(),
            measures["macaulay_duration"], largest, flows["date"].iloc[-1][:4],
        )
        cells = [
            show(priced.at[series, "years_to_maturity"], ".1f"),
            show(measures["macaulay_duration"], ".2f"),
            show(measures["modified_duration"], ".2f"),
            show(measures["convexity"], ".1f"),
            show(measures["position_dv01"], ",.1f"),
        ]
        share = measures["dv01_share_pct"]
        rows.append(charts.bond_row(series, drawn, cells, share, widest, series == bonds[-1], step))

    march = tables["spread"].loc[texts.MARCH]
    years = texts.single_years(tables["equity_correlation"])
    return {
        "hill": charts.hill(tables["curve_yearly"]["spot_pct"].to_dict(), texts.REACH, step),
        "bond_bars": charts.bond_bars(priced["years_to_maturity"].to_dict(), step),
        "bond_rows": "\n".join(rows),
        "march_split": charts.march_split(march["bund_change_bp"], march["spread_change_bp"]),
        "correlation_bars": charts.correlation_bars(
            list(zip(years.index, years["correlation"], years["relation"])),
            tables["equity_correlation"].at[texts.ROLLING, "band"],
        ),
    }


def portfolio_charts(tables, portfolio):
    """Charts and the table of the Portfolio tab, keyed by the names of their gaps."""
    bonds = portfolio.sort_values("maturity")
    held, prices = tables["risk"].loc[bonds["series"]], tables["pricing"]
    ending = dict(zip(bonds["maturity"].dt.year, bonds["series"]))
    paid = tables["payments_yearly"]

    rows = []
    for number, bond in enumerate(bonds.itertuples(), start=1):
        price = prices.loc[bond.series]
        cells = [
            f"{show(bond.coupon_pct, '.2f')}%",
            short_day(bond.maturity),
            show(price["clean_price"], ",.2f"),
            show(price["accrued_interest"], ",.2f"),
            show(price["dirty_price"], ",.2f"),
            f"{show(price['ytm_pct'], '.2f')}%",
            show(held.at[bond.series, "value"], ",.0f"),
        ]
        rows.append(tabs.row(tabs.HOLDINGS, bond.series, cells, longest=number == len(bonds)))

    return {
        "yearly_payments": tabs.yearly_payments([
            (year, coupons, principal, ending.get(year, ""))
            for year, coupons, principal in zip(paid.index, paid["coupon"], paid["principal"])
        ]),
        "payment_years": tabs.year_names(paid.index),
        "holding_rows": "\n".join(rows),
        "value_shares": tabs.share_bar(
            "Share of the value", held["value_share_pct"].to_dict(), with_names=True
        ),
        "risk_shares": tabs.share_bar(
            "Share of the risk", held["dv01_share_pct"].to_dict(), with_names=False
        ),
    }


def curve_charts(tables):
    """The chart and the table of the Yield curve tab, keyed by the names of their gaps."""
    rates, worth = tables["curve_yearly"], tables["discounted"]["present_value"]
    last, rows = rates.index[-1], []
    for year, rate in rates.iterrows():
        forward = "" if year == 1 else f"{show(rate['forward_pct'], '.2f')}%"
        amount = f"PLN {show(worth[year], ',.0f')}"
        cells = [
            f"{show(rate['spot_pct'], '.2f')}%", forward,
            tabs.bar(100 * worth[year] / worth.max(), amount),
        ]
        name = "1 year" if year == 1 else f"{year} years"
        rows.append(tabs.row(tabs.RATES, name, cells, longest=year == last))
    return {
        "curve_hill": tabs.curve_hill(
            rates["spot_pct"].to_dict(), rates["forward_pct"].dropna().to_dict()
        ),
        "curve_years": tabs.curve_years(last),
        "rate_rows": "\n".join(rows),
    }


# How the scenarios are called on the page, and what moves in them
MOVES = {
    "parallel -2 pp": ("Curve down 2 pp", "Every rate falls by 2 pp"),
    "parallel -1 pp": ("Curve down 1 pp", "Every rate falls by 1 pp"),
    "parallel +1 pp": ("Curve up 1 pp", "Every rate rises by 1 pp"),
    "parallel +2 pp": ("Curve up 2 pp", "Every rate rises by 2 pp"),
    texts.STEEPER: ("Steepening", "The 10-year rate rises by 1 pp, the one-year rate stays"),
    texts.FLATTER: ("Flattening", "The one-year rate rises by 1 pp, the 10-year rate stays"),
    "March 2026": (
        "March 2026",
        "The real move from {} to {}".format(
            *(day(date, year=False) for date in scenarios.MARCH_2026)
        ),
    ),
}


def scenario_charts(tables):
    """Charts and the table of the Scenarios tab, keyed by the names of their gaps."""
    whole = tables["scenarios_grid"].xs(texts.WHOLE, level="series")
    results = tables["scenarios"]
    largest, rows = results["change"].abs().max(), []
    for name, (title, move) in MOVES.items():
        result = results.loc[name]
        error = show(result["error"], "+,.0f")
        if name in (texts.STEEPER, texts.FLATTER):
            error = f'<span class="mark">{error}</span>'
        color = "loss" if result["change"] < 0 else "gain"
        cells = [
            move,
            tabs.bar(100 * abs(result["change"]) / largest, show(result["change"], "+,.0f"), color),
            f"{show(result['change_pct'], '+.2f')}%",
            show(result["estimate"], "+,.0f"),
            error,
        ]
        rows.append(tabs.row(tabs.CHANGES, title, cells))

    # The curve today and after both changes of its shape, on one scale
    today = tables["curve_yearly"]["spot_pct"]
    moved = {
        name: today + 100 * scenarios.shift_at(today.index, scenarios.SCENARIOS[name])
        for name in (texts.STEEPER, texts.FLATTER)
    }
    highest = max(rates.max() for rates in moved.values())

    def shape_of(name):
        loss = show(-results.at[name, "change"], ",.0f")
        description = f"{MOVES[name][0]} costs PLN {loss}: the curve today and after the move"
        return tabs.curve_move(
            today.tolist(), moved[name].tolist(), today.min(), highest, description
        )

    return {
        "change_chart": tabs.change_chart(
            whole["change"].to_dict(), whole["from_duration"].to_dict()
        ),
        "scenario_rows": "\n".join(rows),
        "steepening": shape_of(texts.STEEPER),
        "flattening": shape_of(texts.FLATTER),
    }


def one_year_charts(tables, portfolio):
    """Charts and the table of the One-year return tab, keyed by the names of their gaps."""
    bonds, unchanged = texts.by_maturity(portfolio), tables["returns"].loc[texts.NO_MOVE]
    break_even = tables["break_even"].loc[bonds]
    longest_bar = break_even["full_break_even_pp"][~break_even["short_maturity"]].max()
    rows = []
    for series, bond in break_even.iterrows():
        rise = bond["full_break_even_pp"]
        # The bar of a short bond would be several times longer than the others, so it is cut.
        cut = bond["short_maturity"]
        width = 100 if cut else tabs.UNCUT * rise / longest_bar
        cells = [
            f"{show(bond['ytm_pct'], '.2f')}%",
            show(bond["modified_duration_after"], ".2f"),
            f"{show(bond['break_even_pp'], '.2f')} pp",
            tabs.bar(width, f"{show(rise, '.2f')} pp", "cut" if cut else ""),
        ]
        rows.append(tabs.row(tabs.BREAK_EVENS, series, cells, longest=series == bonds[-1]))
    return {
        "year_bars": tabs.year_bars(
            tables["returns_grid"]["result"].to_dict(),
            tables["summary"].at["shift with a zero one-year result", "number"], texts.START,
        ),
        "break_even_rows": "\n".join(rows),
        "source_bar": tabs.source_bar(
            unchanged["coupon"], unchanged["pull_to_par"], unchanged["roll_down"]
        ),
    }


def risk_charts(tables):
    """Charts and the table of the Risk tab, keyed by the names of their gaps."""
    results = tables["var_results"]["result"].tolist()
    limit, worst = tables["var"].loc[texts.MONTHLY, ["var", "worst"]]
    tested = texts.single_years(tables["backtest_years"].loc["main"])
    periods = tables["var_periods"].loc[[texts.MONTHLY[1]]]

    names = {
        texts.MONTHLY: "One month, 95%", texts.FAR: "One month, 99%", texts.DAILY: "One day, 95%",
    }
    levels, rows = tables["var"].loc[list(names)], []
    largest = levels[["var", "es"]].max().max()
    for (name, level) in zip(names.values(), levels.itertuples()):
        cells = [
            tabs.bar(100 * level.var / largest, show(level.var, ",.0f")),
            tabs.bar(100 * level.es / largest, show(level.es, ",.0f")),
            f"{show(level.var_pct, '.2f')}%",
        ]
        rows.append(tabs.row(tabs.LEVELS, name, cells, longest=not rows))
    return {
        "month_hill": tabs.month_hill(results, limit, int(worst)),
        "month_axis": tabs.month_axis(results),
        "failure_bars": tabs.failure_bars(
            list(zip(tested.index, tested["exceedances"], tested["expected"])),
            round(tested["expected"].max()),
            pd.Timestamp(tables["summary"].at["valuation day", "date"]),
        ),
        "period_bars": tabs.period_bars(list(periods.itertuples(index=False, name=None))),
        "level_rows": "\n".join(rows),
    }


# How the groups of weeks from ``equity_summary`` are called on the page
WEEK_GROUPS = {
    texts.WORST_WEEKS: "Ten worst weeks for stocks",
    "all weeks with a fall in WIG20": "All weeks when stocks fell",
    "all weeks": "All weeks",
}


def stock_charts(tables):
    """Charts and the table of the Bonds vs stocks tab, keyed by the names of their gaps."""
    rolling = tables["equity"].dropna()
    dates, band = pd.to_datetime(rolling["date"]), tables["equity_correlation"].at[
        texts.ROLLING, "band"
    ]
    years, rows = texts.single_years(tables["equity_correlation"]), []
    for group, name in WEEK_GROUPS.items():
        weeks = tables["equity_summary"].loc[group]
        gains = f"{show(weeks['gains'], ',')} of {show(weeks['weeks'], ',')}"
        cells = [
            tabs.bar(weeks["gains_pct"], gains),
            f"{show(weeks['gains_pct'], '.0f')}%",
            f"{show(weeks['mean_portfolio_pct'], '+.2f')}%",
            f"{show(weeks['mean_wig20_pct'], '+.2f')}%",
        ]
        rows.append(tabs.row(tabs.WEEKS, name, cells, longest=not rows))
    return {
        "rolling_hill": tabs.rolling_hill(dates, rolling["rolling_correlation"].tolist(), band),
        "rolling_years": tabs.rolling_years(dates),
        "week_rows": "\n".join(rows),
        "correlation_years": charts.correlation_bars(
            list(zip(years.index, years["correlation"], years["relation"])), band,
            zero=127, scale=250,
        ),
    }


def check_charts(tables):
    """The chart of the Checks tab and the words in its table, keyed by the names of their gaps."""
    amount = tables["explain"]["amount"]
    return {
        "result_stairs": tabs.result_stairs(
            amount[EXPLAINED].tolist(), amount["unexplained"], amount["actual result"]
        ),
        "part_names": tabs.part_names(),
        "passed": tabs.verdict("passed"),
        "partly": tabs.verdict("partly"),
    }


# Rows of ``explain`` that add up to the explained part of the result
EXPLAINED = ["coupon", "pull-to-par", "roll-down", "estimate of the yield change"]


def term_drawings(tables, portfolio):
    """Drawings for the 22 terms in the panel, keyed by the names of their gaps."""
    names, bonds = texts.named_bonds(tables, portfolio), texts.by_maturity(portfolio)
    longest, shortest, above = (
        names[words] for words in (texts.LONGEST, texts.SHORTEST, texts.ABOVE_PAR)
    )
    held, priced = tables["risk"].loc[bonds], tables["pricing"].loc[bonds]
    left = priced["years_to_maturity"].tolist()
    break_even = tables["break_even"].loc[bonds]

    # Payments of the longest bond. The table has them for all pieces I hold.
    payments = tables["payments"][tables["payments"]["series"] == longest]
    pieces = portfolio.set_index("series").at[longest, "quantity"]
    amounts = (payments["coupon"] + payments["principal"]) / pieces
    first_year, last_year = payments["date"].iloc[0][:4], payments["date"].iloc[-1][:4]

    def path(series, name):
        points = tables["price_paths"].query("series == @series and line == @name")
        return points["x"].tolist(), points["price"].tolist()

    rates = tables["curve_yearly"]["spot_pct"].to_dict()
    march = tables["spread"].loc[texts.MARCH]
    limit, average = tables["var"].loc[texts.MONTHLY, ["var", "es"]]
    tested = texts.single_years(tables["backtest_years"].loc["main"])
    amount = tables["explain"]["amount"]

    return {
        "draw_coupon": charts.draw_coupon(amounts.tolist(), first_year, last_year),
        "draw_dirty": charts.draw_dirty(
            priced.at[longest, "clean_price"], priced.at[longest, "accrued_interest"]
        ),
        "draw_ytm": charts.draw_ytm(*path(longest, "by yield")),
        "draw_dmac": charts.draw_dmac(
            payments["years"].tolist(), payments["present_value"].tolist(),
            held.at[longest, "macaulay_duration"], last_year,
        ),
        "draw_dmod": charts.draw_dmod(
            (shortest, held.at[shortest, "modified_duration"]),
            (longest, held.at[longest, "modified_duration"]),
        ),
        "draw_conv": charts.draw_conv(),
        "draw_dv01": charts.draw_by_bond("dv01", held["position_dv01"].tolist(), left, ",.1f"),
        "draw_share": charts.draw_share(
            held["value_share_pct"].tolist(), held["dv01_share_pct"].tolist()
        ),
        "draw_curve": charts.draw_curve(rates),
        "draw_boot": charts.draw_boot(),
        "draw_fwd": charts.draw_fwd(
            rates[2], rates[1], tables["curve_yearly"].at[2, "forward_pct"]
        ),
        "draw_bp": charts.draw_bp(march["polish_change_bp"]),
        "draw_spread": charts.draw_spread(march["bund_change_bp"], march["polish_change_bp"]),
        "draw_par": charts.draw_par(
            (above, *path(above, "by time")), (longest, *path(longest, "by time")), last_year
        ),
        "draw_roll": charts.draw_roll(rates),
        "draw_ret": charts.draw_ret(*texts.return_sources(tables)),
        "draw_be": charts.draw_by_bond(
            "be", break_even["full_break_even_pp"].tolist(), left, ".1f",
            cut=break_even["short_maturity"].tolist(),
        ),
        "draw_var": charts.draw_var(limit),
        "draw_es": charts.draw_es(tables["var_results"]["result"].tolist(), limit, average),
        "draw_bt": charts.draw_bt(
            list(zip(tested.index, tested["exceedances"], tested["expected"]))
        ),
        "draw_rho": charts.draw_rho(),
        "draw_pl": charts.draw_pl(
            amount[EXPLAINED].tolist(), amount["unexplained"], amount["actual result"]
        ),
    }


# --- The page ------------------------------------------------------------------------------------


def fill(name, gaps):
    """A template from ``web/`` with its gaps filled. A gap without a text raises KeyError."""
    return Template((WEB / name).read_text(encoding="utf-8")).substitute(gaps)


def font(name):
    """A font file as text, so it can be a part of the page."""
    return base64.b64encode((WEB / "fonts" / f"{name}.woff2").read_bytes()).decode("ascii")


def build(tables, portfolio):
    """The whole page as one text: styles, fonts, script, data of the slider and all tabs."""
    texts.check_sentences(tables, portfolio)
    steps = texts.slider_steps(tables, portfolio)
    start = 4 * texts.START
    places = "; ".join(f"{name}: {value}" for name, value in steps[start]["places"].items())
    gaps = {"start": start, "tone": steps[start]["tone"], "places": places}
    gaps |= steps[start]["texts"]
    gaps |= texts.cell_texts(tables, portfolio)
    gaps |= texts.other_texts(tables, portfolio)
    gaps |= texts.tab_texts(tables, portfolio)
    gaps |= texts.later_texts(tables)
    gaps |= texts.event_texts(tables)
    gaps |= overview_charts(tables, portfolio, steps[start])
    gaps |= portfolio_charts(tables, portfolio)
    gaps |= curve_charts(tables)
    gaps |= scenario_charts(tables)
    gaps |= one_year_charts(tables, portfolio)
    gaps |= risk_charts(tables)
    gaps |= stock_charts(tables)
    gaps |= check_charts(tables)
    gaps |= term_drawings(tables, portfolio)
    gaps["panel"] = fill("terms.html", gaps)

    menu, contents = [], []
    for name, title, term in TABS:
        hidden = "" if name == "overview" else " hidden"
        menu.append(f'<button type="button" class="tab" data-tab="{name}">{title}</button>')
        contents.append(
            f'<div class="page" id="tab-{name}" data-start="{term}"{hidden}>\n'
            f'{fill(f"{name}.html", gaps)}</div>'
        )
    fonts = {
        "archivo": font("archivo"),
        "public_sans": font("public-sans"),
        "public_sans_ext": font("public-sans-ext"),
    }
    steps = keep_together(json.dumps(steps, ensure_ascii=False, separators=(",", ":")))
    return keep_together(fill("page.html", gaps | {
        "menu": "".join(menu),
        "tabs": "\n\n".join(contents),
        "style": fill("style.css", fonts),
        "script": (WEB / "page.js").read_text(encoding="utf-8"),
        "steps": steps,
    }))


def main():
    """Calculate everything from the input files, save the tables and write the page."""
    inputs = load_inputs()
    tables = calculate(**inputs)
    save(tables, pricing.OUTPUT_DIR)
    page = build(read(pricing.OUTPUT_DIR), inputs["portfolio"])
    path = pricing.OUTPUT_DIR / "dashboard.html"
    path.write_text(page, encoding="utf-8", newline="\n")
    print(f"{len(tables)} tables in {pricing.OUTPUT_DIR}")
    print(f"{path}: {path.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
