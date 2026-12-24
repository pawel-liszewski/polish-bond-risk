"""Zero-coupon (spot) yield curve built from bond prices, and forward rates.

Conventions, on top of those in ``pricing``:

* a curve is a pair of arrays: maturities in years (increasing) and spot rates as fractions,
* spot rates are compounded annually,
* between two known points the curve is a straight line, before the first point it is flat,
* there is no rate after the last point: asking for one is an error, not a guess.

Run ``python -m bondrisk.curve`` to build the curve from all quoted bonds. It writes the curve
points to ``output/curve.csv``, yearly spot and forward rates to ``output/curve_yearly.csv`` and
today's value of a later payment to ``output/discounted.csv``.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bondrisk import data, pricing

COMPARISON_YEARS = range(2, 10)  # the reference curve is not reliable below 1.5 years

# Limits for the average and the largest difference from the reference curve, in basis points. They
# were agreed before our curve was calculated. Yields from the reference curve were already known to
# differ from the fixing by 2.5 bp on average and by 11 bp at most.
AVERAGE_LIMIT_BP = 5
LARGEST_LIMIT_BP = 15


def spot_rate(t, curve):
    """Spot rate for any maturity, read from the straight line between two known points.

    s(t) = s(t1) + (t - t1) / (t2 - t1) * (s(t2) - s(t1))

    t: maturity in years (a number or an array), t1 and t2: the nearest shorter and longer
    maturities with a known rate. Before the first point the first rate is used.
    """
    node_times, node_rates = curve
    if np.max(t) > node_times[-1]:
        raise ValueError(f"no spot rate for {np.max(t):.2f} years: the curve ends at "
                         f"{node_times[-1]:.2f}")
    return np.interp(t, node_times, node_rates)


def curve_price(times, amounts, curve):
    """Dirty price of a bond with every payment discounted at the spot rate for its own date.

    P = sum of CF_t / (1 + s_t)^t

    CF_t: payment in PLN, t: years to the payment, s_t: spot rate for t years as a fraction.
    With a single yield for all payments this is ``pricing.dirty_price``.
    """
    return pricing.dirty_price(times, amounts, spot_rate(np.asarray(times), curve))


def bootstrap(bonds):
    """Spot curve that reproduces the price of every bond, built from the shortest bond up.

    P = sum of CF_t / (1 + s_t)^t,  solved for s_T

    bonds: list of (times, amounts, dirty price), T: maturity of the bond being added. Rates up
    to the previous maturity are known. A coupon that falls between the previous maturity and T
    gets a rate from the straight line between them, so s_T is the only unknown. It appears in
    several terms with different powers, which is why ``brentq`` finds it numerically.
    """
    node_times, node_rates = [], []
    for times, amounts, dirty in sorted(bonds, key=lambda bond: bond[0][-1]):
        maturity = times[-1]
        if node_times and maturity == node_times[-1]:
            raise ValueError(f"two bonds mature after {maturity:.2f} years")

        def price_error(rate):
            curve = [*node_times, maturity], [*node_rates, rate]
            return curve_price(times, amounts, curve) - dirty

        rate = brentq(price_error, *pricing.YTM_BRACKET, xtol=1e-12)
        node_times.append(maturity)
        node_rates.append(rate)
    return np.array(node_times), np.array(node_rates)


def forward_rate(s1, t1, s2, t2):
    """Forward rate: the annual rate for the period from t1 to t2 implied by the spot curve.

    (1 + s2)^t2 = (1 + s1)^t1 * (1 + f)^(t2 - t1)
    f = ((1 + s2)^t2 / (1 + s1)^t1)^(1 / (t2 - t1)) - 1

    s1 and s2: spot rates for t1 and t2 years as fractions. Investing for t2 years must give
    the same result as investing for t1 years and then for the rest of the time at f.
    """
    return ((1 + s2) ** t2 / (1 + s1) ** t1) ** (1 / (t2 - t1)) - 1


def quoted_bonds(quotes):
    """Payments and dirty price of every quoted bond, in the form used by ``bootstrap``."""
    prices = pricing.price_table(quotes)["dirty_price"]
    bonds = []
    for bond, dirty in zip(quotes.itertuples(), prices, strict=True):
        _, payment_dates = pricing.coupon_schedule(bond.maturity, bond.settlement_date)
        coupon = bond.coupon_pct / 100 * pricing.FACE
        times, amounts = pricing.cash_flows(coupon, payment_dates, bond.settlement_date)
        bonds.append((times, amounts, dirty))
    return bonds


def node_table(quotes, curve):
    """Curve points: one row per bond with its yield to maturity and spot rate in percent."""
    table = pricing.price_table(quotes).sort_values("years_to_maturity", ignore_index=True)
    table["spot_pct"] = 100 * curve[1]
    return table[["series", "years_to_maturity", "ytm_pct", "spot_pct"]]


def yearly_table(curve, reference=None):
    """Spot rates for whole years and one-year forward rates, in percent.

    ``forward_pct`` in row t is the rate for the year from t - 1 to t. ``reference`` (rates in
    percent indexed by maturity) adds a comparison in basis points for 2 to 9 years.
    """
    years = np.arange(1, int(curve[0][-1]) + 1)
    spots = spot_rate(years, curve)
    table = pd.DataFrame({"years": years, "spot_pct": 100 * spots})
    forwards = forward_rate(spots[:-1], years[:-1], spots[1:], years[1:])
    table["forward_pct"] = [np.nan, *100 * forwards]
    if reference is not None:
        compared = table["years"].isin(COMPARISON_YEARS)
        table["reference_pct"] = table["years"].map(reference).where(compared)
        table["difference_bp"] = 100 * (table["spot_pct"] - table["reference_pct"])
    return table


def discounted_table(yearly):
    """What the face value paid after 1, 2, 3 and more years is worth today, in PLN.

    PV_t = N / (1 + s_t)^t

    N: face value, t: years to the payment, s_t: spot rate for t years as a fraction. The rates
    from ``yearly_table`` are rounded to 0.01 pp first. The dashboard shows them this way, so its
    readers can check every number in this table.
    """
    rates = yearly["spot_pct"].round(2) / 100
    return pd.DataFrame({
        "years": yearly["years"],
        "present_value": pricing.FACE / (1 + rates) ** yearly["years"],
    })


def report(quotes, reference=None):
    """All tables of this module, keyed by the name of the output file."""
    curve = bootstrap(quoted_bonds(quotes))
    yearly = yearly_table(curve, reference)
    return {
        "curve.csv": node_table(quotes, curve),
        "curve_yearly.csv": yearly,
        "discounted.csv": discounted_table(yearly),
    }


def main():
    """Build the curve from all quoted bonds, print it and save it to the output folder."""
    quotes = data.load_quotes()
    reference = None
    if (data.DATA_DIR / "yields.json").exists():
        reference = data.load_reference_curve(quotes["quote_date"].iloc[0])
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in report(quotes, reference).items():
        table.round(6).to_csv(pricing.OUTPUT_DIR / name, index=False, lineterminator="\n")
        print(table.round(4).to_string(index=False, na_rep="-"), end="\n\n")


if __name__ == "__main__":
    main()
