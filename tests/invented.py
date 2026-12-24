"""Two complete sets of invented input files for the tests of the dashboard.

Nothing here is market data: prices come from invented curves, and yields and stocks are random
walks. Both sets have to pass ``texts.check_sentences``, and as many numbers as possible differ
between them. A number that is the same on both pages was probably typed by hand.
"""

import numpy as np
import pandas as pd

from bondrisk import curve, data, pricing, scenarios, var

# Bonds used only to build the curve, as series, coupon in percent and maturity
FIRST_CURVE_BONDS = [
    ("PS0727", 2.5, "2027-07-25"), ("DS1030", 4.0, "2030-10-25"), ("PS0732", 5.0, "2032-07-25"),
    ("DS1034", 5.0, "2034-10-25"), ("DS1135", 5.0, "2035-11-25"),
]
# The two longest bonds have low coupons. They are cheap, so they make a third of the value.
SECOND_PORTFOLIO = [
    ("PS1027", 5.5, "2027-10-20"), ("WS0428", 6.5, "2028-04-24"), ("PS0230", 7.75, "2030-02-14"),
    ("DS0332", 4.5, "2032-03-17"), ("WS1134", 2.5, "2034-11-21"),
]
SECOND_CURVE_BONDS = [
    ("PS0327", 3.25, "2027-03-25"), ("PS1229", 2.25, "2029-12-10"), ("DS0731", 7.0, "2031-07-24"),
    ("PS0933", 1.5, "2033-09-21"), ("DS0734", 5.0, "2034-07-24"),
]


def bonds(rows):
    """Series, coupons and maturities as a table."""
    table = pd.DataFrame(rows, columns=["series", "coupon_pct", "maturity"])
    return table.assign(maturity=pd.to_datetime(table["maturity"]))


def quotes(table, spot_curve, day, settlement, largest_difference_bp):
    """Quotes of bonds priced on an invented curve and rounded to 0.01% of the face value.

    The published yields differ from ours by at most ``largest_difference_bp``.
    """
    table = table[["series", "coupon_pct", "maturity"]].sort_values("maturity", ignore_index=True)
    table["quote_date"], table["settlement_date"] = pd.Timestamp(day), pd.Timestamp(settlement)
    table["clean_price"] = 100.0  # replaced below, needed only to read the schedules of payments
    table["fixing_yield_pct"] = 0.0
    dirty = [curve.curve_price(*flows[:2], spot_curve) for flows in curve.quoted_bonds(table)]
    accrued = pricing.price_table(table)["accrued_interest"]
    table["clean_price"] = ((np.array(dirty) - accrued) / 10).round(2)
    table["bid"], table["ask"] = table["clean_price"] - 0.5, table["clean_price"] + 0.5
    differences = largest_difference_bp * np.cos(np.arange(len(table)))
    differences[-1] = largest_difference_bp
    table["fixing_yield_pct"] = pricing.price_table(table)["ytm_pct"] + differences / 100
    return table


def markets(start, end, seeds, storm, relation):
    """Random yields of Polish bonds and values of a stock index, with a holiday every 25 days.

    seeds: of the random numbers, one for yields and one for stocks, storm: a year with large moves,
    in which yields rise in spring and in autumn and fall back in summer and in December,
    relation: for chosen years, how closely stocks follow bonds (1 always together, 0 not at all).

    As in the real data, one bad year makes most of the losses, of the failures of the daily VaR and
    of the correlation with stocks. Many sentences on the page say so.
    """
    dates = pd.bdate_range(start, end)
    needed = dates.isin(pd.to_datetime([*var.JUMP_DAYS, *scenarios.MARCH_2026, end]))
    dates = dates[needed | (np.arange(len(dates)) % 25 != 9)]
    days, stormy = len(dates), dates.year == storm
    trend = 0.03 * (stormy & dates.month.isin([3, 4, 9, 10]))
    trend -= 0.03 * (stormy & dates.month.isin([6, 7, 12]))
    trend += 0.015 * ((dates > scenarios.MARCH_2026[0]) & (dates <= scenarios.MARCH_2026[1]))

    rng = np.random.default_rng(seeds[0])
    shocks = rng.normal(size=days)  # common to all maturities, and in some years to stocks
    yields = pd.DataFrame({"date": dates})
    for tenor in data.PL_TENORS:
        moves = np.where(stormy, 0.08, 0.045) * shocks + trend + rng.normal(0, 0.015, days)
        yields[tenor] = (5 + np.cumsum(moves)).round(4)

    follows = pd.Series(dates.year).map(relation).fillna(0).to_numpy()
    own = np.random.default_rng(seeds[1]).normal(size=days)
    stocks = np.sqrt(1 - follows**2) * own - follows * shocks
    closes = 2000 * np.cumprod(1 + np.where(stormy, 0.015, 0.011) * stocks)
    return yields, pd.DataFrame({"date": dates, "close": closes.round(2)})


def bunds(before, after):
    return pd.DataFrame({"date": pd.to_datetime(scenarios.MARCH_2026), "y10": [before, after]})


def smooth_curve(far, drop):
    """A reference curve in percent for 1 to 10 years. It rises towards ``far`` and never dips."""
    years = np.arange(1, 11)
    return pd.Series(far - drop * np.exp(-years / 4.5), index=years)


def first_set():
    """The real portfolio (it is public) on an invented day in 2027."""
    portfolio = data.load_portfolio()
    table = pd.concat([portfolio, bonds(FIRST_CURVE_BONDS)])
    yields_pl, wig20 = markets(
        "2021-01-04", "2027-02-04", (1, 13809), 2023, {2022: 0.6, 2023: 0.6}
    )
    return {
        "portfolio": portfolio,
        "quotes": quotes(
            table, ([0.5, 1, 2, 3, 5, 7, 10], [0.037, 0.039, 0.045, 0.051, 0.057, 0.061, 0.064]),
            "2027-02-04", "2027-02-08", 0.4,
        ),
        "new_quotes": quotes(
            table, ([0.5, 1, 2, 3, 5, 7, 10], [0.036, 0.038, 0.043, 0.049, 0.054, 0.059, 0.062]),
            "2027-03-04", "2027-03-08", 0.4,
        ),
        "yields_pl": yields_pl,
        "yields_de": bunds(2.61, 2.92),
        "bond_yields": [5.02, 5.89],
        "march_series": [
            ["WS0428", "WS0429", "PS0130", "DS1033"],
            ["WS0428", "WS0429", "PS0130", "PS1031", "DS1033"],
        ],
        "reference": smooth_curve(6.81, 3.5),
        "wig20": wig20,
    }


def second_set():
    """Another portfolio, another day, a shorter curve and a history that starts a year later."""
    portfolio = bonds(SECOND_PORTFOLIO).assign(quantity=40)
    table = pd.concat([portfolio, bonds(SECOND_CURVE_BONDS)])
    yields_pl, wig20 = markets(
        "2022-01-03", "2026-04-22", (4, 13147), 2024, {2024: 0.5, 2025: 0.45}
    )
    return {
        "portfolio": portfolio,
        "quotes": quotes(
            table, ([0.4, 1, 2, 4, 6, 9], [0.053, 0.056, 0.0595, 0.0648, 0.0663, 0.0697]),
            "2026-04-22", "2026-04-24", 0.3,
        ),
        "new_quotes": quotes(
            table, ([0.4, 1, 2, 4, 6, 9], [0.052, 0.0545, 0.0585, 0.0636, 0.0660, 0.0692]),
            "2026-05-14", "2026-05-18", 0.3,
        ),
        "yields_pl": yields_pl,
        "yields_de": bunds(2.48, 2.71),
        "bond_yields": [4.96, 5.68],
        "march_series": [["PS1027", "WS0428", "PS0230"], ["PS1027", "WS0428"]],
        "reference": smooth_curve(7.16, 1.9),
        "wig20": wig20,
    }
