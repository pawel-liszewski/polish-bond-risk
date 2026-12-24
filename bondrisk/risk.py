"""Interest rate risk: duration, convexity and DV01 of a bond and of the portfolio.

Conventions, on top of those in ``pricing``:

* P is always the dirty price, because that is the amount actually paid for the bond,
* every bond is discounted with its own yield to maturity,
* the portfolio measures assume that all yields move by the same amount.

Each measure can be calculated in two ways: from its formula, and from prices alone after moving
the yield up and down by 1 bp (``bumped_measures``). The tests check that both agree.

Run ``python -m bondrisk.risk`` to write the risk of the portfolio to ``output/risk.csv``.
"""

import numpy as np
import pandas as pd

from bondrisk import data, pricing

BASIS_POINT = 0.0001  # 1 bp = 0.01 percentage point, as a fraction


def macaulay_duration(times, amounts, y):
    """Macaulay duration: the average waiting time for the payments, in years.

    D_Mac = (1 / P) * sum of t * CF_t / (1 + y)^t

    P: dirty price in PLN, CF_t: payment in PLN, t: years to the payment, y: annual yield as
    a fraction. Each time is weighted by the share of that payment in the price.
    """
    times = np.asarray(times)
    present_values = np.asarray(amounts) / (1 + y) ** times
    return float(np.sum(times * present_values) / pricing.dirty_price(times, amounts, y))


def modified_duration(macaulay, y):
    """Modified duration: percentage fall in price when the yield rises by 1 percentage point.

    D_mod = D_Mac / (1 + y),  used as  dP / P = -D_mod * dy

    D_Mac: Macaulay duration in years, y: annual yield as a fraction, dP / P: relative change
    in price, dy: change in yield as a fraction. Valid for one coupon a year.
    """
    return macaulay / (1 + y)


def convexity(times, amounts, y):
    """Convexity: how strongly the price curve bends away from the straight line of duration.

    Conv = (1 / P) * sum of t * (t + 1) * CF_t / (1 + y)^(t + 2)

    P: dirty price in PLN, CF_t: payment in PLN, t: years to the payment, y: annual yield as
    a fraction. It adds 1/2 * Conv * dy^2 to the relative change in price, which is positive
    whether the yield rises or falls.
    """
    times = np.asarray(times)
    terms = times * (times + 1) * np.asarray(amounts) / (1 + y) ** (times + 2)
    return float(np.sum(terms) / pricing.dirty_price(times, amounts, y))


def dv01(modified, value):
    """DV01: change in value in PLN when the yield moves by 1 basis point.

    DV01 = D_mod * P * 0.0001

    D_mod: modified duration, P: dirty price of one bond in PLN, or the value of a whole
    position to get the DV01 of the position. Given as a positive number: this much is lost
    when the yield rises by 1 bp.
    """
    return modified * value * BASIS_POINT


def bumped_measures(times, amounts, y):
    """Modified duration, convexity and DV01 from three prices, without the formulas above.

    D_mod = (P_down - P_up) / (2 * P_0 * dy)
    Conv  = (P_up + P_down - 2 * P_0) / (P_0 * dy^2)
    DV01  = (P_down - P_up) / 2

    P_0: dirty price at the yield y, P_up and P_down: prices at y + dy and y - dy, dy: 1 bp.
    An independent check, because it uses nothing but the pricing function.
    """
    base = pricing.dirty_price(times, amounts, y)
    up = pricing.dirty_price(times, amounts, y + BASIS_POINT)
    down = pricing.dirty_price(times, amounts, y - BASIS_POINT)
    return (
        (down - up) / (2 * base * BASIS_POINT),
        (up + down - 2 * base) / (base * BASIS_POINT**2),
        (down - up) / 2,
    )


def portfolio_risk(values, modified, convexities):
    """Value, modified duration, convexity and DV01 of the whole portfolio.

    w_i = V_i / V
    D_port = sum of w_i * D_mod,i
    Conv_port = sum of w_i * Conv_i
    DV01_port = sum of DV01_i

    V_i: value of position i in PLN (dirty price * quantity), V: value of the portfolio,
    w_i: share of the position in it, D_mod,i, Conv_i and DV01_i: measures of the position.
    """
    values = np.asarray(values)
    weights = values / values.sum()
    return {
        "value": float(values.sum()),
        "modified_duration": float(np.sum(weights * np.asarray(modified))),
        "convexity": float(np.sum(weights * np.asarray(convexities))),
        "position_dv01": float(np.sum(dv01(np.asarray(modified), values))),
    }


def risk_table(portfolio, quotes):
    """Risk of every position: one row per series, amounts in PLN, shares in percent.

    ``dv01`` is for one bond and ``position_dv01`` for all bonds held in that series.
    """
    data.check_portfolio_is_quoted(portfolio, quotes)
    priced = pricing.price_table(quotes).set_index("series")
    settlement = quotes["settlement_date"].iloc[0]
    rows = []
    for bond in portfolio.itertuples():
        dirty = priced.loc[bond.series, "dirty_price"]
        y = priced.loc[bond.series, "ytm_pct"] / 100
        _, payment_dates = pricing.coupon_schedule(bond.maturity, settlement)
        coupon = bond.coupon_pct / 100 * pricing.FACE
        times, amounts = pricing.cash_flows(coupon, payment_dates, settlement)
        macaulay = macaulay_duration(times, amounts, y)
        modified = modified_duration(macaulay, y)
        rows.append({
            "series": bond.series,
            "quantity": bond.quantity,
            "value": dirty * bond.quantity,
            "macaulay_duration": macaulay,
            "modified_duration": modified,
            "convexity": convexity(times, amounts, y),
            "dv01": dv01(modified, dirty),
            "position_dv01": dv01(modified, dirty * bond.quantity),
        })
    table = pd.DataFrame(rows)
    table["value_share_pct"] = 100 * table["value"] / table["value"].sum()
    table["dv01_share_pct"] = 100 * table["position_dv01"] / table["position_dv01"].sum()
    return table


def report(portfolio, quotes):
    """The table of this module, keyed by the name of the output file: positions and portfolio."""
    table = risk_table(portfolio, quotes)
    total = portfolio_risk(table["value"], table["modified_duration"], table["convexity"])
    total |= {
        "series": "PORTFOLIO",
        "quantity": table["quantity"].sum(),
        "value_share_pct": 100.0,
        "dv01_share_pct": 100.0,
    }
    return {"risk.csv": pd.concat([table, pd.DataFrame([total])], ignore_index=True)}


def main():
    """Measure the risk of the portfolio, print it and save it to output/risk.csv."""
    table = report(data.load_portfolio(), data.load_quotes())["risk.csv"]
    pricing.OUTPUT_DIR.mkdir(exist_ok=True)
    table.round(6).to_csv(pricing.OUTPUT_DIR / "risk.csv", index=False, lineterminator="\n")
    print(table.round(4).to_string(index=False, na_rep="-"))


if __name__ == "__main__":
    main()
