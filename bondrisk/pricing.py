"""Price, accrued interest, current yield and yield to maturity of fixed-coupon bonds.

Conventions used in the whole module:

* PS, DS and WS bonds pay one coupon a year and have a face value of 1000 PLN,
* amounts are in PLN per bond, yields are fractions (6% is 0.06),
* time to a payment is counted from the settlement date as days / 365,
* a coupon paid on the settlement date belongs to the seller.

The formulas for prices and yields take times in years, not dates. Dates are turned into times
in one place only (``coupon_schedule`` and ``cash_flows``).

Run ``python -m bondrisk.pricing`` to write ``output/pricing.csv`` (prices and yields),
``output/payments.csv`` (every payment still to come), ``output/payments_yearly.csv`` (the same by
year) and ``output/price_paths.csv`` (points for two drawings of the price).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bondrisk import data

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

FACE = 1000.0  # PLN
DAYS_PER_YEAR = 365
YTM_BRACKET = (-0.5, 1.0)  # the yield is searched between -50% and 100%
DRAWN_YIELDS = np.linspace(-0.04, 0.04, 21)  # distance from today's yield, see ``price_paths``


def coupon_schedule(maturity, settlement):
    """Last coupon date on or before settlement, and the list of coupon dates after it.

    Coupons are paid every year on the day and month of maturity, so the dates are found by
    stepping back from maturity one year at a time until settlement is reached.
    """
    maturity, settlement = pd.Timestamp(maturity), pd.Timestamp(settlement)
    if settlement >= maturity:
        raise ValueError(f"settlement {settlement:%Y-%m-%d} is not before maturity")
    dates = [maturity]
    while dates[0] > settlement:
        dates.insert(0, maturity - pd.DateOffset(years=len(dates)))
    return dates[0], dates[1:]


def cash_flows(coupon, payment_dates, settlement):
    """Times (years) and amounts (PLN) of the payments still to come.

    t = days from settlement to payment / 365
    amount = C, and C + N on the last date

    C: annual coupon in PLN, N: face value. Returns two arrays: times, amounts.
    """
    settlement = pd.Timestamp(settlement)
    times = np.array([(day - settlement).days for day in payment_dates]) / DAYS_PER_YEAR
    amounts = np.full(len(times), float(coupon))
    amounts[-1] += FACE
    return times, amounts


def accrued_interest(coupon, last_coupon, next_coupon, settlement):
    """Interest earned by the seller since the last coupon, in PLN.

    AI = C * (days since the last coupon) / (days in the coupon period)

    C: annual coupon in PLN. The coupon period has 365 days, or 366 with 29 February inside.
    """
    elapsed = (pd.Timestamp(settlement) - pd.Timestamp(last_coupon)).days
    period = (pd.Timestamp(next_coupon) - pd.Timestamp(last_coupon)).days
    return coupon * elapsed / period


def dirty_price(times, amounts, y):
    """Dirty price: the sum of all future payments discounted to the settlement date.

    P = sum of CF_t / (1 + y)^t

    CF_t: payment in PLN (coupon, or coupon plus face value), t: years to the payment,
    y: annual yield as a fraction.
    """
    return float(np.sum(np.asarray(amounts) / (1 + y) ** np.asarray(times)))


def clean_price(dirty, accrued):
    """Clean price, the one quoted on the market.

    P_clean = P_dirty - AI

    P_dirty: amount actually paid in PLN, AI: accrued interest in PLN.
    """
    return dirty - accrued


def current_yield(coupon, clean):
    """Current yield: annual coupon divided by the clean price.

    CY = C / P_clean

    C: annual coupon in PLN, P_clean: clean price in PLN. It ignores the gain or loss between
    the price and the face value, which yield to maturity includes.
    """
    return coupon / clean


def ytm(dirty, times, amounts):
    """Yield to maturity: the yield y at which the model price equals the market price.

    P_market = sum of CF_t / (1 + y)^t,  solved for y

    P_market: dirty market price in PLN, CF_t: payment in PLN, t: years to the payment.
    There is no closed formula for y, so ``brentq`` narrows the range in ``YTM_BRACKET``
    until both sides agree. The price always falls when y rises, so there is one solution.
    """
    return brentq(lambda y: dirty_price(times, amounts, y) - dirty, *YTM_BRACKET, xtol=1e-12)


def price_table(quotes):
    """Price every quoted bond: one row per series, amounts in PLN per bond, yields in percent.

    The market gives the clean price as a percentage of face value. Accrued interest is added
    to get the dirty price, and the yield to maturity is solved from the dirty price.
    """
    rows = []
    for bond in quotes.itertuples():
        coupon = bond.coupon_pct / 100 * FACE
        clean = bond.clean_price / 100 * FACE
        last_coupon, payment_dates = coupon_schedule(bond.maturity, bond.settlement_date)
        times, amounts = cash_flows(coupon, payment_dates, bond.settlement_date)
        accrued = accrued_interest(coupon, last_coupon, payment_dates[0], bond.settlement_date)
        dirty = clean + accrued
        rows.append({
            "series": bond.series,
            "years_to_maturity": times[-1],
            "clean_price": clean,
            "accrued_interest": accrued,
            "dirty_price": dirty,
            "current_yield_pct": 100 * current_yield(coupon, clean),
            "ytm_pct": 100 * ytm(dirty, times, amounts),
            "fixing_yield_pct": bond.fixing_yield_pct,
        })
    return pd.DataFrame(rows)


def held_bonds(portfolio, quotes):
    """The bonds of the portfolio one by one: row, times, amounts and yield to maturity.

    Times are in years from settlement and amounts in PLN for one bond.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    yields = price_table(quotes).set_index("series")["ytm_pct"] / 100
    settlement = quotes["settlement_date"].iloc[0]
    for bond in portfolio.itertuples():
        _, payment_dates = coupon_schedule(bond.maturity, settlement)
        times, amounts = cash_flows(bond.coupon_pct / 100 * FACE, payment_dates, settlement)
        yield bond, payment_dates, times, amounts, yields[bond.series]


def payment_table(portfolio, quotes):
    """Every payment still to come: one row per series and date, in PLN for all bonds held.

    PV_t = CF_t / (1 + y)^t

    CF_t: payment in PLN (``coupon`` plus ``principal``), t: years to the payment, y: yield to
    maturity of the bond. The present values of one series add up to its value today, so each of
    them shows how much of that value comes from a single payment.
    """
    tables = []
    for bond, payment_dates, times, amounts, y in held_bonds(portfolio, quotes):
        coupon = bond.coupon_pct / 100 * FACE
        tables.append(pd.DataFrame({
            "series": bond.series,
            "date": [f"{day:%Y-%m-%d}" for day in payment_dates],
            "years": times,
            "coupon": bond.quantity * coupon,
            "principal": bond.quantity * (amounts - coupon),
            "present_value": bond.quantity * amounts / (1 + y) ** times,
        }))
    return pd.concat(tables, ignore_index=True)


def yearly_payments(payments):
    """What the portfolio pays in every calendar year in PLN: coupons, principal and their sum."""
    years = payments["date"].str[:4].astype(int).rename("year")
    table = payments.groupby(years)[["coupon", "principal"]].sum().reset_index()
    return table.assign(total=table["coupon"] + table["principal"])


def price_paths(portfolio, quotes):
    """Points of two lines for every bond held: ``x`` and the price of one bond in PLN.

    * ``by yield``: the dirty price for yields up to 4 pp below and above today's one. ``x`` is the
      yield in percent, and the middle point is the price today.
    * ``by time``: the clean price today and on every coupon date, if the yield never changes. ``x``
      is the time from settlement in years. Interest starts again from zero on a coupon date, so
      the clean price is then the dirty price of the payments that are left. On the last date only
      the face value is left. This is pull-to-par.
    """
    clean = price_table(quotes).set_index("series")["clean_price"]
    rows = []
    for bond, _, times, amounts, y in held_bonds(portfolio, quotes):
        for change in DRAWN_YIELDS:
            price = dirty_price(times, amounts, y + change)
            rows.append((bond.series, "by yield", 100 * (y + change), price))
        rows.append((bond.series, "by time", 0.0, clean[bond.series]))
        for paid, now in enumerate(times[:-1], start=1):
            price = dirty_price(times[paid:] - now, amounts[paid:], y)
            rows.append((bond.series, "by time", now, price))
        rows.append((bond.series, "by time", times[-1], FACE))
    return pd.DataFrame(rows, columns=["series", "line", "x", "price"])


def report(portfolio, quotes):
    """All tables of this module, keyed by the name of the output file."""
    data.check_portfolio_is_quoted(portfolio, quotes)
    payments = payment_table(portfolio, quotes)
    return {
        "pricing.csv": price_table(quotes[quotes["series"].isin(portfolio["series"])]),
        "payments.csv": payments,
        "payments_yearly.csv": yearly_payments(payments),
        "price_paths.csv": price_paths(portfolio, quotes),
    }


def main():
    """Price the portfolio bonds, list their payments, save all tables and print the short ones."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in report(data.load_portfolio(), data.load_quotes()).items():
        table.round(6).to_csv(OUTPUT_DIR / name, index=False, lineterminator="\n")
        short = len(table) <= 20
        print(f"{name}: {len(table)} rows")
        print(table.round(4).to_string(index=False) if short else "(not printed)", end="\n\n")


if __name__ == "__main__":
    main()
