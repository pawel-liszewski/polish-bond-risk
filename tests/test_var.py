"""VaR and ES from the historical simulation, the quick formula and the backtest."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import test_reference as ref
from bondrisk import curve, data, risk, scenarios, var
from test_data import local_file
from test_scenarios import flat, sample_inputs

SHORT_BONDS = ["WS0428", "WS0429", "PS0130"]  # less than 5 years left in the sample quotes
JUMPS = pd.to_datetime(["2022-06-20", "2022-08-03", "2022-10-12", "2023-01-09"])


def history(**columns):
    """A yield history in percent on consecutive business days. All numbers are invented."""
    frame = pd.DataFrame(columns)
    frame.insert(0, "date", pd.bdate_range("2026-01-05", periods=len(frame)))
    return frame


def changes_of(*rows):
    """Changes in the 1-, 2-, 5- and 10-year rates as fractions, one row per window."""
    dates = pd.bdate_range("2026-01-05", periods=len(rows))
    return pd.DataFrame(rows, index=dates, columns=data.PL_TENORS, dtype=float)


def parallel_changes(moves):
    """The same change in all four rates."""
    return changes_of(*([move] * 4 for move in moves))


def daily_results(values):
    return pd.Series(values, index=pd.bdate_range("2021-01-04", periods=len(values)), dtype=float)


def random_results(count):
    return daily_results(np.random.default_rng(seed=1).normal(0, 1000, count))


# --- VaR and ES -------------------------------------------------------------------------


def test_reference_var_and_es():
    assert var.value_at_risk(ref.SAMPLE_RESULTS, 0.80) == ref.VAR_80
    assert var.expected_shortfall(ref.SAMPLE_RESULTS, 0.80) == ref.ES_80
    assert var.value_at_risk(ref.SAMPLE_RESULTS[::-1], 0.80) == ref.VAR_80  # any order


def test_a_worse_extreme_changes_es_but_not_var():
    # 40 days, so the worst 5% are two days: the losses of 12 and 7.
    results = [-12, -7, -4, -3, -2, *range(35)]
    assert var.value_at_risk(results, 0.95) == 7
    assert var.expected_shortfall(results, 0.95) == 9.5
    results[0] = -30
    assert var.value_at_risk(results, 0.95) == 7
    assert var.expected_shortfall(results, 0.95) == 18.5


@pytest.mark.parametrize(
    "count, level, expected",
    [
        (10, 0.80, 2),
        (1000, 0.95, 50),
        (10_000, 0.95, 500),
        (1452, 0.95, 73),  # 72.6
        (1452, 0.99, 15),  # 14.52
        (1448, 0.95, 72),  # 72.4
        (250, 0.95, 13),  # 12.5: halves go up, but round(250 * 0.05) gives 12
        (250, 0.99, 3),  # 2.5
    ],
)
def test_tail_count(count, level, expected):
    assert var.tail_count(count, level) == expected
    assert len(var.worst_results(np.zeros(count), level)) == expected


def test_too_few_results_are_rejected():
    with pytest.raises(ValueError, match="40 results are too few for the 99% level"):
        var.value_at_risk(np.zeros(40), 0.99)


def test_separate_periods():
    # 80 windows, so the worst 5% are four. They end on days 0, 20, 41 and 70.
    results = np.zeros(80)
    results[[0, 20, 41, 70]] = -3, -1, -4, -2
    # Windows of 21 days that end 20 days apart share a day, 21 days apart they do not.
    assert var.separate_periods(results, 0.95, 21) == 3
    assert var.separate_periods(results, 0.95, 20) == 4
    assert var.separate_periods(results, 0.95, 71) == 1


def test_periods_with_dates():
    # The same four windows as above, now as results on business days from 4 January 2021.
    results = daily_results(np.zeros(80))
    results.iloc[[0, 20, 41, 70]] = -3, -1, -4, -2
    table = var.period_table(results, (0.95, 0.975), 21)
    assert table["level_pct"].tolist() == [95, 95, 95, 97.5, 97.5]
    assert table["first_end"].tolist() == [
        "2021-01-04", "2021-03-02", "2021-04-12", "2021-01-04", "2021-03-02",
    ]
    assert table["last_end"].tolist()[0] == "2021-02-01"
    assert table["windows"].tolist() == [2, 1, 1, 1, 1]
    assert table["largest_loss"].tolist() == [3, 4, 2, 3, 4]


# --- From the history to results ------------------------------------------------------------


def test_yield_changes():
    yields = history(
        y1=[2.0, 2.1, 2.3, 2.2], y2=[3.0, 3.0, 3.1, 3.3], y5=[4.0] * 4, y10=[5.0, 4.0, 4.5, 4.4]
    )
    changes = var.yield_changes(yields, 2)
    assert changes.index.strftime("%Y-%m-%d").tolist() == ["2026-01-07", "2026-01-08"]
    assert changes["y1"].tolist() == pytest.approx([0.003, 0.001])
    assert changes["y2"].tolist() == pytest.approx([0.001, 0.003])
    assert changes["y5"].tolist() == [0, 0]
    assert changes["y10"].tolist() == pytest.approx([-0.005, 0.004])
    assert len(var.yield_changes(yields, 1)) == 3


def test_change_over_a_dropped_day():
    # The jump to 2.6 on 6 January disappears both ways: 2.0 to 2.1 and then 2.1 to 2.2.
    yields = data.drop_days(history(y1=[2.0, 2.6, 2.1, 2.2]), ["2026-01-06"])
    assert var.yield_changes(yields, 1)["y1"].tolist() == pytest.approx([0.001, 0.001])


def test_reference_bond_in_the_simulation():
    # 100 bonds with 3 years left on a flat curve at 6%. There is no 29 February between the
    # dates, so the times are whole years.
    terms = {"series": ["PS0327"], "coupon_pct": [5.0], "maturity": pd.to_datetime(["2027-03-01"])}
    portfolio = pd.DataFrame(terms | {"quantity": [100]})
    quotes = pd.DataFrame(terms | {
        "settlement_date": pd.to_datetime(["2024-03-01"]), "clean_price": [ref.PRICE_AT_6 / 10],
        "fixing_yield_pct": [6.0],
    })
    results = var.simulate(portfolio, quotes, flat(0.06), parallel_changes([0.01, -0.01]))
    expected = [100 * (price - ref.PRICE_AT_6) for price in (ref.PRICE_AT_7, ref.PRICE_AT_5)]
    assert results["PS0327"].tolist() == pytest.approx(expected, abs=100 * ref.PRICE_TOL)


def test_simulation_agrees_with_the_scenarios():
    portfolio, quotes, spot_curve = sample_inputs()
    uneven = [0.004, 0.009, 0.007, -0.002]
    changes = changes_of([0.01] * 4, uneven, [0.0] * 4)
    results = var.simulate(portfolio, quotes, spot_curve, changes)
    assert results.index.equals(changes.index)
    assert results.columns.tolist() == portfolio["series"].tolist()

    cases = {"up": scenarios.SCENARIOS["parallel +1 pp"], "uneven": ([1, 2, 5, 10], uneven)}
    table = scenarios.scenario_table(portfolio, quotes, spot_curve, cases).set_index("scenario")
    for row, name in enumerate(cases):
        assert results.iloc[row].tolist() == pytest.approx(table.loc[name, "change"].tolist())
    assert results.iloc[2].tolist() == [0] * 6


def test_every_bond_reacts_to_its_own_maturities():
    portfolio, quotes, spot_curve = sample_inputs()
    ten_year_only = var.simulate(portfolio, quotes, spot_curve, changes_of([0, 0, 0, 0.01]))
    assert (ten_year_only[SHORT_BONDS] == 0).all(axis=None)
    assert (ten_year_only.drop(columns=SHORT_BONDS) < 0).all(axis=None)
    # Without the 1-year rate, all payments in the first 2 years use the 2-year rate.
    no_one_year = changes_of([-0.02, 0.01, 0.01, 0.01]).drop(columns="y1")
    results = var.simulate(portfolio, quotes, spot_curve, no_one_year)
    expected = var.simulate(portfolio, quotes, spot_curve, parallel_changes([0.01]))
    assert results.to_numpy() == pytest.approx(expected.to_numpy())


def test_unquoted_bond_is_rejected():
    portfolio, quotes, spot_curve = sample_inputs()
    with pytest.raises(ValueError, match="WS0429"):
        var.simulate(
            portfolio, quotes[quotes["series"] != "WS0429"], spot_curve, parallel_changes([0.01])
        )


# --- The quick formula --------------------------------------------------------------------------


def test_reference_formula():
    formula = var.parametric_var(ref.PORTFOLIO_DV01, 30, 0.95)
    assert formula == pytest.approx(ref.NORMAL_VAR_95, abs=ref.NORMAL_TOL)
    formula = var.parametric_es(ref.PORTFOLIO_DV01, 30, 0.95)
    assert formula == pytest.approx(ref.NORMAL_ES_95, abs=ref.NORMAL_TOL)


@pytest.mark.parametrize("level, z, k", [(0.95, 1.645, 2.063), (0.99, 2.326, 2.665)])
def test_multipliers_of_the_formula(level, z, k):
    assert var.parametric_var(1, 1, level) == pytest.approx(z, abs=0.0005)
    assert var.parametric_es(1, 1, level) == pytest.approx(k, abs=0.0005)


def test_weighted_change():
    changes = changes_of([0.0, 0.001, 0.0, 0.002], [0.0015] * 4)
    # Bonds with 2 and 10 years left. The second one has three times the DV01: (10 + 3 * 20) / 4.
    weighted = var.weighted_change(changes, [2.0, 10.0], [50.0, 150.0])
    assert weighted.tolist() == pytest.approx([17.5, 15.0])
    assert weighted.index.equals(changes.index)


@pytest.mark.parametrize("level", var.LEVELS)
def test_simulation_agrees_with_the_formula_for_normal_changes(level):
    # Parallel moves spread evenly over a normal distribution with sigma = 10 bp. Nothing is
    # random, so what remains is convexity, which the formula leaves out.
    count = 2000
    changes = parallel_changes(0.001 * norm.ppf((np.arange(count) + 0.5) / count))
    portfolio, quotes, spot_curve = sample_inputs()
    results = var.simulate(portfolio, quotes, spot_curve, changes).sum(axis=1)
    dv01s = risk.risk_table(portfolio, quotes)["position_dv01"]
    weighted = var.weighted_change(changes, [2.0] * 6, dv01s)

    table = var.check_table([(1, (level,), results, weighted)], dv01s.sum()).iloc[0]
    assert table["sigma_bp"] == pytest.approx(10, rel=0.01)
    assert table["mean_bp"] == pytest.approx(0, abs=1e-9)
    assert table["var_ratio"] == pytest.approx(1, abs=0.02)
    assert table["es_ratio"] == pytest.approx(1, abs=0.02)


# --- Backtest ------------------------------------------------------------------------------------


def test_backtest_by_hand():
    results = daily_results([-1, -3, 2, 0, 1, -4, -4, -5, 3])
    # Five days and the 80% level: VaR is the largest loss of the five days before.
    tested = var.backtest(results, level=0.80, window=5)
    assert tested["date"].tolist() == results.index[5:].tolist()
    assert tested["result"].tolist() == [-4, -4, -5, 3]
    assert tested["var"].tolist() == [3, 4, 4, 5]
    # On the second day the loss of 4 is equal to VaR, which is not an exceedance.
    assert tested["exceeded"].tolist() == [True, False, True, False]


@pytest.mark.parametrize(
    "age, matters",
    [
        (-1, False),  # the next day
        (0, False),  # the day that is checked
        (1, True),
        (250, True),
        (251, False),  # already outside the window
    ],
)
def test_var_uses_only_the_250_days_before(age, matters):
    results, day = random_results(300), 270
    before = var.backtest(results).loc[day - var.WINDOW, "var"]
    results.iloc[day - age] = -1e6
    after = var.backtest(results).loc[day - var.WINDOW, "var"]
    if matters:
        assert after > before
    else:
        assert after == before


def test_var_reaches_a_new_level_after_13_large_losses():
    # 250 calm days and then a loss of 10 every day. The 13th worst result stays at the old level
    # until there are 13 large losses in the window, so exactly the first 13 are exceedances.
    results = daily_results([-1, 1] * 125 + [-10] * 20)
    assert var.backtest(results)["exceeded"].tolist() == [True] * 13 + [False] * 7


def test_share_of_exceedances_when_days_are_independent():
    tested = var.backtest(random_results(20_250))
    assert tested["exceeded"].mean() == pytest.approx(13 / 251, abs=0.005)


def test_backtest_needs_more_days_than_the_window():
    with pytest.raises(ValueError, match="250 days are too few"):
        var.backtest(random_results(250))


def test_exceedances_by_year_and_in_march_2026():
    dates = pd.bdate_range("2025-12-29", "2026-04-03")
    hits = ["2025-12-30", "2026-02-27", "2026-03-02", "2026-03-31", "2026-04-01"]
    tested = pd.DataFrame({"date": dates, "exceeded": dates.isin(pd.to_datetime(hits))})
    table = var.exceedance_table(tested).set_index("period")
    assert table.index.tolist() == ["2025", "2026", "March 2026", "all days"]
    assert table["days"].tolist() == [3, 67, 22, 70]
    assert table["exceedances"].tolist() == [1, 4, 2, 5]  # 27 February and 1 April are not March
    assert table["expected"].tolist() == pytest.approx([n * 13 / 251 for n in (3, 67, 22, 70)])
    assert table.loc["March 2026", "share_pct"] == pytest.approx(100 * 2 / 22)


# --- The whole report ----------------------------------------------------------------------------


def invented_history():
    """Random yields with a jump up on every jump day; they end after the valuation day."""
    dates = pd.bdate_range("2022-05-02", "2026-02-27")
    rng = np.random.default_rng(seed=2)
    common = rng.normal(0, 0.06, len(dates))
    yields = pd.DataFrame({"date": dates})
    for name in data.PL_TENORS:
        yields[name] = 4 + np.cumsum(common + rng.normal(0, 0.02, len(dates)))
    yields.loc[yields["date"].isin(JUMPS), data.PL_TENORS] += 3
    return yields


def plain_results(yields, days, portfolio, quotes, spot_curve):
    """Results of the positions, written out again without ``yield_changes``."""
    rates = yields[data.PL_TENORS].to_numpy() / 100
    changes = pd.DataFrame(rates[days:] - rates[:-days], columns=data.PL_TENORS)
    return var.simulate(portfolio, quotes, spot_curve, changes)


def test_report():
    portfolio, quotes, spot_curve = sample_inputs()
    everything = invented_history()
    tables = var.report(portfolio, quotes, everything)

    # Only the days up to the valuation day (5 January 2026) are used.
    yields = everything[everything["date"] <= "2026-01-05"]
    assert len(yields) < len(everything)
    assert tables["var_results.csv"]["date"].iloc[-1] == "2026-01-05"
    assert tables["backtest.csv"]["date"].iloc[-1] == "2026-01-05"

    # The periods hold all of the worst windows, and VaR counts the same periods.
    periods = tables["var_periods.csv"].groupby("level_pct")
    main = tables["var.csv"][tables["var.csv"]["version"] == "main"].set_index("level_pct")
    assert periods["windows"].sum().to_dict() == main["worst"].to_dict()
    assert periods.size().to_dict() == main["separate_periods"].to_dict()

    jumps = yields["date"].isin(JUMPS)
    inputs = portfolio, quotes, spot_curve
    month, day = (plain_results(yields, days, *inputs) for days in (21, 1))
    clean_month, clean_day = (plain_results(yields[~jumps], days, *inputs) for days in (21, 1))
    # The 2-year rate also in the place of the 1-year rate, but only for WS0428.
    from_two_years = plain_results(yields.assign(y1=yields["y2"]), 21, *inputs)
    versions = {
        "main": month.sum(axis=1),
        "without jump days": clean_month.sum(axis=1),
        "WS0428 from the 2-year rate": month.assign(WS0428=from_two_years["WS0428"]).sum(axis=1),
        "daily, last 250 days": day.sum(axis=1).iloc[-250:],
    }
    value = risk.risk_table(portfolio, quotes)["value"].sum()
    table = tables["var.csv"]
    assert table["version"].unique().tolist() == list(versions)
    assert table["level_pct"].tolist() == [95, 99] * 3 + [95]
    assert table["horizon_days"].tolist() == [21] * 6 + [1]
    for row in table.itertuples():
        worst = sorted(versions[row.version])[:row.worst]
        assert row.windows == len(versions[row.version])
        assert row.var == pytest.approx(-worst[-1])
        assert row.es == pytest.approx(-sum(worst) / row.worst)
        assert row.var_pct == pytest.approx(100 * row.var / value)
        assert row.es_pct == pytest.approx(100 * row.es / value)
    main, clean = table["version"] == "main", table["version"] == "without jump days"
    assert table.loc[clean, "windows"].iloc[0] == table.loc[main, "windows"].iloc[0] - 4
    assert (table.loc[clean, "es"].to_numpy() < table.loc[main, "es"].to_numpy()).all()

    saved = tables["var_results.csv"]["result"], tables["backtest.csv"]["result"]
    assert saved[0].tolist() == pytest.approx(month.sum(axis=1).tolist())
    assert saved[1].tolist() == pytest.approx(day.sum(axis=1).iloc[250:].tolist())
    years = tables["backtest_years.csv"].set_index(["version", "period"])
    for name, results in (("main", day), ("without jump days", clean_day)):
        tested = var.backtest(results.sum(axis=1))
        assert years.loc[(name, "all days"), "days"] == len(tested)
        assert years.loc[(name, "all days"), "exceedances"] == tested["exceeded"].sum()


def test_report_compares_the_formula_with_the_same_windows():
    portfolio, quotes, _ = sample_inputs()
    yields = invented_history()
    tables = var.report(portfolio, quotes, yields)
    check, main = tables["var_check.csv"], tables["var.csv"]
    yields = yields[yields["date"] <= "2026-01-05"]
    held = risk.risk_table(portfolio, quotes)
    years = (portfolio["maturity"] - pd.Timestamp("2026-01-07")).dt.days / 365
    weights = held["position_dv01"] / held["position_dv01"].sum()

    assert check["horizon_days"].tolist() == [21, 21, 1]
    assert check["level_pct"].tolist() == [95, 99, 95]
    for row, simulated in zip(check.itertuples(), (0, 1, 6)):
        changes = yields[data.PL_TENORS].diff(row.horizon_days).dropna() * 100
        if row.horizon_days == 1:
            changes = changes.iloc[-250:]
        moves = np.array([
            sum(weights * np.interp(years, [1, 2, 5, 10], change)) for change in changes.to_numpy()
        ])
        assert row.mean_bp == pytest.approx(moves.mean())
        assert row.sigma_bp == pytest.approx(moves.std(ddof=1))
        assert row.dv01 == pytest.approx(held["position_dv01"].sum())
        assert row.var_ratio * row.formula_var == pytest.approx(main["var"][simulated])
        assert row.es_ratio * row.formula_es == pytest.approx(main["es"][simulated])


# --- Real data ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    """Portfolio, quotes, yields and the report on the real data; skipped where they are missing."""
    quotes = data.load_quotes(local_file("quotes.csv"))
    yields = data.load_yields(local_file("yields_pl.csv"), data.PL_TENORS)
    yields = data.history_until(yields, quotes["quote_date"].iloc[0])
    portfolio = data.load_portfolio()
    return portfolio, quotes, yields, var.report(portfolio, quotes, yields)


def test_real_var_and_es(real):
    *_, tables = real
    table = tables["var.csv"].set_index(["version", "level_pct"])
    assert table.loc[("main", 95), ["windows", "worst"]].tolist() == [1452, 73]
    assert table.loc[("main", 99), ["windows", "worst"]].tolist() == [1452, 15]
    assert table.loc[("without jump days", 95), "windows"] == 1448
    assert (table["es"] >= table["var"]).all()
    # Simulated and quick results have the same order of magnitude.
    ratios = tables["var_check.csv"][["var_ratio", "es_ratio"]]
    assert ((ratios > 0.5) & (ratios < 2)).all(axis=None)


def test_real_simulation_repeats_the_march_2026_stress_test(real):
    portfolio, quotes, yields, _ = real
    spot_curve = curve.bootstrap(curve.quoted_bonds(quotes))
    # From 27 February to 31 March 2026 there are 22 trading days.
    changes = var.yield_changes(yields, 22).loc[["2026-03-31"]]
    result = var.simulate(portfolio, quotes, spot_curve, changes).sum(axis=1).iloc[0]
    march = {"March 2026": scenarios.historical_shift(yields, *scenarios.MARCH_2026)}
    table = scenarios.scenario_table(portfolio, quotes, spot_curve, march)
    assert result == pytest.approx(table["change"].sum())


def test_real_backtest_days(real):
    *_, tables = real
    years = tables["backtest_years.csv"].set_index(["version", "period"]).loc["main"]
    assert years["days"].to_dict() == {
        "2022": 251, "2023": 249, "2024": 248, "2025": 249, "2026": 225,
        "March 2026": 22, "all days": 1222,
    }


def test_real_jump_days_follow_one_rule(real):
    # More than 20 bp one way and on the next day more than 20 bp back, for the same maturity.
    _, _, yields, _ = real
    today = 100 * yields.set_index("date").diff()
    tomorrow = today.shift(-1)
    jumps = ((today > 20) & (tomorrow < -20)) | ((today < -20) & (tomorrow > 20))
    assert today.index[jumps.any(axis=1)].tolist() == JUMPS.tolist()
