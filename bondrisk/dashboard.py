"""Build the dashboard: ``python -m bondrisk.dashboard`` writes ``output/dashboard.html``.

1. ``calculate`` runs all modules, so old results never get on the page.
2. ``save`` writes every table to a CSV file in ``output/``.
3. ``read`` takes back only the columns listed in ``PAGE_TABLES``.
4. ``build`` fills the templates from ``web/`` with texts from ``texts.py`` and charts from
   ``charts.py``.

The page is one file without calculations. Its script only switches between texts prepared here.
"""

import base64
import json
from pathlib import Path
from string import Template

import pandas as pd

from bondrisk import (
    charts, curve, data, equity, explain, pricing, returns, risk, scenarios, summary, texts, var,
)
from bondrisk.words import show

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
# Prices and yields of bonds outside the portfolio, rates of Yield Cartography and values of WIG20
# are licensed. They are not on this list, so they cannot get on the page.
PAGE_TABLES = {
    "pricing": (
        ["series"],
        ["years_to_maturity", "clean_price", "accrued_interest", "dirty_price", "ytm_pct"],
    ),
    "payments": ([], ["series", "date", "years", "coupon", "principal", "present_value"]),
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
    "scenarios_grid": (
        ["shift_pp", "series"], ["change", "change_pct", "from_duration", "from_convexity"],
    ),
    "scenarios": (["scenario"], ["change", "change_pct"]),
    "spread": (["polish_yield"], ["polish_change_bp", "bund_change_bp", "spread_change_bp"]),
    "returns": (["scenario"], ["value", "coupon", "pull_to_par", "roll_down", "result_pct"]),
    "var": (["version", "level_pct"], ["windows", "worst", "var", "es", "var_pct"]),
    "var_results": ([], ["result"]),
    "backtest_years": (["version", "period"], ["days", "exceedances", "expected"]),
    "equity_summary": (["group"], ["answer"]),
    "equity_worst": ([], ["portfolio_pct"]),
    "equity_correlation": (["period"], ["weeks", "correlation", "band", "relation"]),
    "explain": (["item"], ["amount"]),
    "explain_bonds": (["series"], ["cash_coupon"]),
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
        "reference": data.load_reference_curve(quotes["quote_date"].iloc[0]),
        "wig20": data.load_wig20(),
    }


def calculate(portfolio, quotes, new_quotes, yields_pl, yields_de, bond_yields, reference, wig20):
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
    return tables | summary.report(portfolio, quotes, new_quotes, yields_pl, tables)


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
    sources = ["coupon", "pull-to-par", "roll-down", "estimate of the yield change"]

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
            amount[sources].tolist(), amount["unexplained"], amount["actual result"]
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
    gaps = {"start": start, "tone": steps[start]["tone"], "lift": steps[start]["lift"]}
    gaps |= steps[start]["texts"]
    gaps |= texts.cell_texts(tables, portfolio)
    gaps |= texts.other_texts(tables, portfolio)
    gaps |= overview_charts(tables, portfolio, steps[start])
    gaps |= term_drawings(tables, portfolio)
    gaps["panel"] = fill("terms.html", gaps)
    ready = {"overview": fill("overview.html", gaps)}

    menu, tabs = [], []
    for name, title, term in TABS:
        content = ready.get(name) or fill("later.html", {"title": title})
        hidden = "" if name == "overview" else " hidden"
        menu.append(f'<button type="button" class="tab" data-tab="{name}">{title}</button>')
        tabs.append(
            f'<div class="page" id="tab-{name}" data-start="{term}"{hidden}>\n{content}</div>'
        )
    fonts = {
        "archivo": font("archivo"),
        "public_sans": font("public-sans"),
        "public_sans_ext": font("public-sans-ext"),
    }
    return fill("page.html", gaps | {
        "menu": "".join(menu),
        "tabs": "\n\n".join(tabs),
        "style": fill("style.css", fonts),
        "script": (WEB / "page.js").read_text(encoding="utf-8"),
        "steps": json.dumps(steps, ensure_ascii=False, separators=(",", ":")),
    })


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
