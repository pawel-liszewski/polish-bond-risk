"""Price, accrued interest, current yield and yield to maturity of fixed-coupon bonds.

Conventions used in the whole module:

* PS, DS and WS bonds pay one coupon a year and have a face value of 1000 PLN,
* amounts are in PLN per bond, yields are fractions (6% is 0.06),
* time to a payment is counted from the settlement date as days / 365,
* a coupon paid on the settlement date belongs to the seller.

The formulas for prices and yields take times in years, not dates. Dates are turned into times
in one place only (``coupon_schedule`` and ``cash_flows``).

Run ``python -m bondrisk.pricing`` to price the portfolio and write ``output/pricing.csv``.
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


def main():
    """Price the portfolio bonds, print the table and save it to output/pricing.csv."""
    portfolio, quotes = data.load_portfolio(), data.load_quotes()
    data.check_portfolio_is_quoted(portfolio, quotes)
    table = price_table(quotes[quotes["series"].isin(portfolio["series"])])
    OUTPUT_DIR.mkdir(exist_ok=True)
    table.round(6).to_csv(OUTPUT_DIR / "pricing.csv", index=False, lineterminator="\n")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
