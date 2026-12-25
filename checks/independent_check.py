"""The main results calculated once more, with separate code.

This script does not import anything from ``bondrisk`` and uses only the standard library: no
numpy, no pandas and no scipy. It reads the input files from ``data/``, calculates the results
from the formulas and compares them with the tables in ``output/``. Where another method exists,
it is used here: bisection instead of brentq, plain loops instead of arrays, and the correlation
from sums.

Run ``python checks/independent_check.py`` after ``python -m bondrisk.dashboard``. It needs the
input files from ``data/SOURCES.md``, which are not all in this repository. It prints every
comparison and ends with an error when a difference is too large: PLN 0.01 for amounts, 0.0001 for
yields, durations, percentages and correlations, and nothing for counts and dates.
"""

import csv
import json
import math
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACE = 1000
PLN, MEASURE, EXACT = 0.01, 0.0001, 0.0
TENORS = [1, 2, 5, 10]

compared, wrong, largest = 0, [], {PLN: 0.0, MEASURE: 0.0}


# --- Reading and comparing -----------------------------------------------------------------------


def read(path):
    with open(ROOT / path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def table(name, *keys):
    """A table from output/ as a dictionary of rows. The key is one column or a few of them."""
    rows = {}
    for row in read(f"output/{name}.csv"):
        rows[tuple(row[key] for key in keys) if len(keys) > 1 else row[keys[0]]] = row
    return rows


def compare(name, mine, theirs, tolerance, silent=False):
    """Compare one number or date with the table and remember the result."""
    global compared
    compared += 1
    if isinstance(mine, str):
        difference, good = "", mine == theirs
    else:
        difference = abs(mine - float(theirs))
        good = difference <= tolerance
        if tolerance in largest:
            largest[tolerance] = max(largest[tolerance], difference)
    if not good:
        wrong.append(name)
    if not silent or not good:
        shown = mine if isinstance(mine, str) else f"{mine:,.4f}"
        print(f"{'ok   ' if good else 'WRONG'} {name:<58} {shown:>14}  table: {theirs}")


def day(text):
    return date.fromisoformat(text)


# --- Bonds and the curve -------------------------------------------------------------------------


def solve(function, low, high):
    """The zero of a falling function, by halving the range."""
    for _ in range(200):
        middle = (low + high) / 2
        if function(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def line(t, times, values):
    """The value for t from straight lines between the points, constant outside them."""
    if t <= times[0]:
        return values[0]
    for n in range(1, len(times)):
        if t <= times[n]:
            part = (t - times[n - 1]) / (times[n] - times[n - 1])
            return values[n - 1] + part * (values[n] - values[n - 1])
    return values[-1]


def value(flows, rate):
    """Payments discounted to today. rate: a function that gives the rate for t years."""
    return sum(amount / (1 + rate(t)) ** t for t, amount in flows)


def flat(y):
    return lambda t: y


def moved(curve, tenors, changes):
    return lambda t: line(t, *curve) + line(t, tenors, changes)


def bond(row):
    """Payments, accrued interest, dirty price and yield of one quoted bond."""
    settlement, maturity = day(row["settlement_date"]), day(row["maturity"])
    coupon, dates = FACE * float(row["coupon_pct"]) / 100, [maturity]
    while dates[-1] > settlement:
        dates.append(maturity.replace(year=dates[-1].year - 1))
    last, following = dates[-1], sorted(dates[:-1])
    flows = [((paid - settlement).days / 365, coupon) for paid in following]
    flows[-1] = (flows[-1][0], coupon + FACE)
    accrued = coupon * (settlement - last).days / (following[0] - last).days
    dirty = FACE * float(row["clean_price"]) / 100 + accrued
    y = solve(lambda rate: value(flows, flat(rate)) - dirty, -0.5, 1.0)
    return {"flows": flows, "accrued": accrued, "dirty": dirty, "ytm": y, "coupon": coupon,
            "dates": following, "end": flows[-1][0]}


def bootstrap(bonds):
    """Spot rates for the maturities of all bonds, from the shortest one."""
    times, rates = [], []
    for item in sorted(bonds.values(), key=lambda one: one["end"]):
        def error(rate, item=item):
            curve = [*times, item["end"]], [*rates, rate]
            return value(item["flows"], lambda t: line(t, *curve)) - item["dirty"]
        found = solve(error, -0.5, 1.0)
        times.append(item["end"])
        rates.append(found)
    return times, rates


def measures(flows, y):
    """Price, modified duration and convexity for the yield y."""
    price = value(flows, flat(y))
    weighted = sum(t * amount / (1 + y) ** t for t, amount in flows)
    squared = sum(t * (t + 1) * amount / (1 + y) ** (t + 2) for t, amount in flows)
    return price, weighted / price / (1 + y), squared / price


def later(flows, years):
    """Payments after some time, and the cash received until then."""
    return ([(t - years, amount) for t, amount in flows if t > years],
            sum(amount for t, amount in flows if t <= years))


quotes = {row["series"]: row for row in read("data/quotes.csv")}
new_quotes = {row["series"]: row for row in read("data/quotes_2026-12-21.csv")}
bonds = {name: bond(row) for name, row in quotes.items()}
new_bonds = {name: bond(row) for name, row in new_quotes.items()}
held = {row["series"]: int(row["quantity"]) for row in read("data/portfolio.csv")}
curve, new_curve = bootstrap(bonds), bootstrap(new_bonds)
today = next(iter(quotes.values()))["quote_date"]
total = sum(count * bonds[name]["dirty"] for name, count in held.items())


def whole(change):
    """Sum over the portfolio of a result for one bond."""
    return sum(count * change(bonds[name]) for name, count in held.items())


print("--- Portfolio: prices, yields, duration and DV01")
pricing, risk = table("pricing", "series"), table("risk", "series")
dv01 = {}
for name, count in held.items():
    item = bonds[name]
    price, modified, convexity = measures(item["flows"], item["ytm"])
    dv01[name] = count * price * modified * 0.0001
    compare(f"{name} dirty price", item["dirty"], pricing[name]["dirty_price"], PLN)
    compare(f"{name} yield, %", 100 * item["ytm"], pricing[name]["ytm_pct"], MEASURE)
    compare(f"{name} modified duration", modified, risk[name]["modified_duration"], MEASURE)
    compare(f"{name} convexity", convexity, risk[name]["convexity"], MEASURE)
    compare(f"{name} DV01 of the position", dv01[name], risk[name]["position_dv01"], PLN)
compare("value of the portfolio", total, risk["PORTFOLIO"]["value"], PLN)
compare("DV01 of the portfolio", sum(dv01.values()), risk["PORTFOLIO"]["position_dv01"], PLN)

print("\n--- Yield curve")
summary = table("summary", "item")
yearly = table("curve_yearly", "years")
for point, rate, row in zip(*curve, read("output/curve.csv"), strict=True):
    compare(f"spot rate for {point:.2f} years, %", 100 * rate, row["spot_pct"], MEASURE, True)
snapshot = next(one for one in json.loads((ROOT / "data/yields.json").read_text("utf-8"))["snaps"]
                if one["date"] == today)
reference = dict(zip(snapshot["pl_tenors"], snapshot["pl_curve"], strict=True))
spots = {year: line(year, *curve) for year in range(1, 10)}
for year in range(1, 10):
    compare(f"spot rate for {year} years, %", 100 * spots[year], yearly[str(year)]["spot_pct"],
            MEASURE)
    if year > 1:
        forward = (1 + spots[year]) ** year / (1 + spots[year - 1]) ** (year - 1) - 1
        compare(f"forward rate for year {year}, %", 100 * forward,
                yearly[str(year)]["forward_pct"], MEASURE)
apart = [100 * abs(100 * spots[year] - reference[year]) for year in range(2, 10)]
compare("average difference from the reference curve, bp", sum(apart) / len(apart),
        summary["average difference from the reference curve"]["number"], MEASURE)
compare("largest difference from the reference curve, bp", max(apart),
        summary["largest difference from the reference curve"]["number"], MEASURE)
long = [name for name in bonds if bonds[name]["end"] > 1]
compare("bonds compared with the fixing", len(long),
        summary["bonds compared with the fixing"]["number"], EXACT)
compare("largest difference from the fixing, bp",
        max(abs(100 * (100 * bonds[name]["ytm"] - float(quotes[name]["fixing_yield_pct"])))
            for name in long),
        summary["largest difference from the fixing"]["number"], MEASURE)


print("\n--- Scenarios: full repricing and the quick formula")
history = [(row["date"], [float(row[f"y{tenor}"]) / 100 for tenor in TENORS])
           for row in read("data/yields_pl.csv") if row["date"] <= today]
place = {when: n for n, (when, _) in enumerate(history)}


def change_between(first, last):
    return [b - a for a, b in zip(history[first][1], history[last][1], strict=True)]


march = change_between(place["2026-02-27"], place["2026-03-31"])
shifts = {f"parallel {pp:+d} pp": ([1, 10], [pp / 100] * 2) for pp in (-2, -1, 1, 2)}
shifts |= {"bear steepening": ([1, 10], [0, 0.01]), "bear flattening": ([1, 10], [0.01, 0]),
           "March 2026": (TENORS, march)}


def repriced(tenors, changes):
    """Change in the value of the portfolio after a move of the curve, from full repricing."""
    return whole(lambda item: value(item["flows"], moved(curve, tenors, changes)) - item["dirty"])


def quick(tenors, changes):
    """The same change from duration and convexity."""
    def one(item):
        price, modified, convexity = measures(item["flows"], item["ytm"])
        dy = line(item["end"], tenors, changes)
        return price * (-modified * dy + convexity * dy**2 / 2)
    return whole(one)


scenarios = table("scenarios", "scenario")
for name, shift in shifts.items():
    compare(f"{name}, full repricing", repriced(*shift), scenarios[name]["change"], PLN)
    compare(f"{name}, quick formula", quick(*shift), scenarios[name]["estimate"], PLN)
grid = table("scenarios_grid", "series", "shift_pp")
errors = []
for quarter in range(-12, 13):
    shift = [1, 10], [quarter / 400] * 2
    row = grid["PORTFOLIO", str(quarter / 4)]
    compare(f"slider {quarter / 4:+.2f} pp", repriced(*shift), row["change"], PLN, True)
    if abs(quarter) <= 8:
        errors.append(abs(quick(*shift) - repriced(*shift)))
print(f"      error of the quick formula up to 2 pp: PLN {max(errors):.2f} at most")


print("\n--- One-year return and break-even")


def year_sources(item, tenors, changes):
    left, cash = later(item["flows"], 1)
    same_yield = value(left, flat(item["ytm"]))
    same_curve = value(left, lambda t: line(t, *curve))
    after = value(left, moved(curve, tenors, changes))
    return [cash, same_yield - item["dirty"], same_curve - same_yield, after - same_curve]


returns = table("returns", "scenario")
for name, shift in [("curve unchanged", ([1], [0])), *shifts.items()]:
    parts = [whole(lambda item, n=n: year_sources(item, *shift)[n]) for n in range(4)]
    for part, column in zip(parts, ("coupon", "pull_to_par", "roll_down", "yield_change"),
                            strict=True):
        compare(f"{name}, {column}", part, returns[name][column], PLN, name != "curve unchanged")
    compare(f"{name}, result", sum(parts), returns[name]["result"], PLN)

even = table("break_even", "series")


def after_year(item, dy):
    left, cash = later(item["flows"], 1)
    return cash + value(left, flat(item["ytm"] + dy)) - item["dirty"]


for name in held:
    item = bonds[name]
    modified = measures(later(item["flows"], 1)[0], item["ytm"])[1]
    compare(f"{name} break-even, pp", 100 * item["ytm"] / modified, even[name]["break_even_pp"],
            MEASURE)
    compare(f"{name} break-even from full repricing, pp",
            100 * solve(lambda dy, item=item: after_year(item, dy), 0, 1),
            even[name]["full_break_even_pp"], MEASURE)
weights = {name: held[name] * bonds[name]["dirty"] / total for name in held}
average_yield = sum(weights[name] * bonds[name]["ytm"] for name in held)
average_duration = sum(
    weights[name] * measures(later(bonds[name]["flows"], 1)[0], bonds[name]["ytm"])[1]
    for name in held
)
compare("portfolio break-even, pp", 100 * average_yield / average_duration,
        even["PORTFOLIO"]["break_even_pp"], MEASURE)
compare("portfolio break-even from full repricing, pp",
        100 * solve(lambda dy: whole(lambda item: after_year(item, dy)), 0, 1),
        even["PORTFOLIO"]["full_break_even_pp"], MEASURE)


print("\n--- Risk: VaR, ES, periods and the backtest")


def simulated(days):
    """Result of today's portfolio for every window: list of (last day, PLN)."""
    return [(history[n][0], repriced(TENORS, change_between(n - days, n)))
            for n in range(days, len(history))]


def tail(results, share):
    """The worst results from the largest loss. Halves are rounded up."""
    return sorted(results)[:math.floor(round(len(results) * share, 6) + 0.5)]


var = table("var", "version", "level_pct")
monthly = simulated(21)
for (when, result), row in zip(monthly, read("output/var_results.csv"), strict=True):
    compare(f"month to {when}", result, row["result"], PLN, True)
months = [result for _, result in monthly]
periods = read("output/var_periods.csv")
for level, share in (("95.0", 0.05), ("99.0", 0.01)):
    worst, row = tail(months, share), var["main", level]
    compare(f"monthly VaR {level}%", -worst[-1], row["var"], PLN)
    compare(f"monthly ES {level}%", -sum(worst) / len(worst), row["es"], PLN)
    compare(f"number of the worst months, {level}%", len(worst), row["worst"], EXACT)
    groups = []
    for n, result in enumerate(months):
        if result <= worst[-1]:
            if groups and n - groups[-1][-1] < 21:
                groups[-1].append(n)
            else:
                groups.append([n])
    rows = [row for row in periods if row["level_pct"] == level]
    compare(f"separate periods, {level}%", len(groups), len(rows), EXACT)
    for group, row in zip(groups, rows, strict=False):
        name = f"period {monthly[group[0]][0]} to {monthly[group[-1]][0]}"
        compare(f"{name}, months", len(group), row["windows"], EXACT)
        compare(f"{name}, first", monthly[group[0]][0], row["first_end"], EXACT, True)
        compare(f"{name}, last", monthly[group[-1]][0], row["last_end"], EXACT, True)
n = months.index(min(months))
compare("worst month, result", months[n], summary["worst month, result"]["number"], PLN)
compare("worst month, first day", history[n][0], summary["worst month, first day"]["date"], EXACT)
compare("worst month, last day", monthly[n][0], summary["worst month, last day"]["date"], EXACT)

daily = simulated(1)
days = [result for _, result in daily]
last = tail(days[-250:], 0.05)
compare("daily VaR 95%", -last[-1], var["daily, last 250 days", "95.0"]["var"], PLN)
compare("daily ES 95%", -sum(last) / len(last), var["daily, last 250 days", "95.0"]["es"], PLN)

tested = []
for (when, result), n, row in zip(daily[250:], range(250, len(daily)),
                                  read("output/backtest.csv"), strict=True):
    limit = -tail(days[n - 250:n], 0.05)[-1]
    compare(f"daily VaR on {when}", limit, row["var"], PLN, True)
    tested.append((when, result < -limit))
years = table("backtest_years", "version", "period")
for year in [*sorted({when[:4] for when, _ in tested}), "all days"]:
    chosen = [failed for when, failed in tested if year in (when[:4], "all days")]
    compare(f"days with a loss larger than VaR, {year}", sum(chosen),
            years["main", year]["exceedances"], EXACT)
    compare(f"expected days, {year}", len(chosen) * 13 / 251, years["main", year]["expected"],
            MEASURE)
after_failure = [b for (_, a), (_, b) in zip(tested, tested[1:], strict=False) if a]
after_calm = [b for (_, a), (_, b) in zip(tested, tested[1:], strict=False) if not a]
print(f"      after a day with a failure the next day fails in "
      f"{100 * sum(after_failure) / len(after_failure):.1f}% of cases, after an ordinary day in "
      f"{100 * sum(after_calm) / len(after_calm):.1f}%")


print("\n--- Bonds vs stocks")


def rho(pairs):
    """Correlation from sums: (n Sxy - Sx Sy) / sqrt((n Sxx - Sx^2) (n Syy - Sy^2))."""
    count = len(pairs)
    sx, sy = sum(x for x, _ in pairs), sum(y for _, y in pairs)
    sxy = sum(x * y for x, y in pairs)
    sxx, syy = sum(x * x for x, _ in pairs), sum(y * y for _, y in pairs)
    return (count * sxy - sx * sy) / math.sqrt((count * sxx - sx**2) * (count * syy - sy**2))


closes = {row["date"]: float(row["close"]) for row in read("data/wig20.csv")}
ends = {}
for when, _ in history:
    if when in closes:
        ends[day(when).isocalendar()[:2]] = when  # the last common day of the week stays
ends = list(ends.values())
weeks = []
for before, now in zip(ends, ends[1:], strict=False):
    stocks = 100 * (closes[now] / closes[before] - 1)
    bond_result = 100 * repriced(TENORS, change_between(place[before], place[now])) / total
    weeks.append((now, stocks, bond_result))
rolling = {weeks[n - 1][0]: rho([week[1:] for week in weeks[n - 52:n]])
           for n in range(52, len(weeks) + 1)}
for (when, stocks, bond_result), row in zip(weeks, read("output/equity.csv"), strict=True):
    compare(f"week to {when}", when, row["date"], EXACT, True)
    compare(f"WIG20 in the week to {when}, %", stocks, row["wig20_pct"], MEASURE, True)
    compare(f"portfolio in the week to {when}, %", bond_result, row["portfolio_pct"], MEASURE,
            True)
    if when in rolling:
        compare(f"52 weeks to {when}", rolling[when], row["rolling_correlation"], MEASURE, True)

correlations = table("equity_correlation", "period")
compare("correlation, all weeks", rho([week[1:] for week in weeks]),
        correlations["all weeks"]["correlation"], MEASURE)
by_year = {}
for year in sorted({week[0][:4] for week in weeks}):
    by_year[year] = rho([week[1:] for week in weeks if week[0][:4] == year])
    compare(f"correlation, {year}", by_year[year], correlations[year]["correlation"], MEASURE)
strongest = max(by_year, key=by_year.get)
compare("correlation without the strongest year",
        rho([week[1:] for week in weeks if week[0][:4] != strongest]),
        summary["correlation without this year"]["number"], MEASURE)
compare("52-week correlations", len(rolling), summary["52-week correlations"]["number"], EXACT)
compare("52-week correlations that could be chance",
        sum(abs(one) < 2 / math.sqrt(52) for one in rolling.values()),
        summary["52-week correlations by chance"]["number"], EXACT)
for name, chosen in (("lowest 52 weeks", min), ("highest 52 weeks", max)):
    when = chosen(rolling, key=rolling.get)
    compare(name, rolling[when], correlations[name]["correlation"], MEASURE)
    compare(f"{name}, last week", when, correlations[name]["last_week"], EXACT)

groups = {"10 worst weeks of WIG20": sorted(weeks, key=lambda week: week[1])[:10],
          "all weeks with a fall in WIG20": [week for week in weeks if week[1] < 0],
          "all weeks": weeks}
answers = table("equity_summary", "group")
for name, chosen in groups.items():
    row = answers[name]
    compare(f"{name}: number", len(chosen), row["weeks"], EXACT)
    compare(f"{name}: gains on bonds", sum(week[2] > 0 for week in chosen), row["gains"], EXACT)
    compare(f"{name}: bonds, average %", sum(week[2] for week in chosen) / len(chosen),
            row["mean_portfolio_pct"], MEASURE)
    compare(f"{name}: WIG20, average %", sum(week[1] for week in chosen) / len(chosen),
            row["mean_wig20_pct"], MEASURE)


print("\n--- One real month: P&L explain")
first, second = (day(next(iter(rows.values()))["settlement_date"]) for rows in (quotes, new_quotes))
passed = (second - first).days / 365
points = sorted(point for point in {*curve[0], *new_curve[0]}
                if point <= min(curve[0][-1], new_curve[0][-1]))
changes = [line(point, *new_curve) - line(point, *curve) for point in points]
sums = dict.fromkeys(
    ("coupon", "pull-to-par", "roll-down", "yield change", "actual result",
     "estimate of the yield change"), 0.0,
)
for name, count in held.items():
    old, new = bonds[name], new_bonds[name]
    paid = old["coupon"] * sum(when <= second for when in old["dates"])
    left, _ = later(old["flows"], passed)
    interest = paid + new["accrued"] - old["accrued"]
    same_yield = value(left, flat(old["ytm"]))
    same_curve = value(left, lambda t: line(t, *curve))
    rolled = solve(lambda y, left=left, price=same_curve: value(left, flat(y)) - price, -0.5, 1.0)
    _, modified, convexity = measures(left, rolled)
    dy = line(left[-1][0], points, changes)
    parts = {
        "coupon": interest,
        "pull-to-par": (same_yield - new["accrued"]) - (old["dirty"] - old["accrued"]),
        "roll-down": same_curve - same_yield,
        "yield change": new["dirty"] - same_curve,
        "actual result": new["dirty"] + paid - old["dirty"],
        "estimate of the yield change": same_curve * (-modified * dy + convexity * dy**2 / 2),
    }
    for source, amount in parts.items():
        sums[source] += count * amount
explain = table("explain", "item")
for source, amount in sums.items():
    compare(source, amount, explain[source]["amount"], PLN)
unexplained = (sums["actual result"] - sums["coupon"] - sums["pull-to-par"] - sums["roll-down"]
               - sums["estimate of the yield change"])
compare("unexplained", unexplained, explain["unexplained"]["amount"], PLN)
compare("limit", max(300, abs(sums["yield change"]) / 10), explain["limit"]["amount"], PLN)


print(f"\n{compared:,} comparisons, {len(wrong)} wrong. Largest difference: PLN "
      f"{largest[PLN]:.6f} for amounts and {largest[MEASURE]:.7f} for other measures.")
sys.exit(1 if wrong else 0)
