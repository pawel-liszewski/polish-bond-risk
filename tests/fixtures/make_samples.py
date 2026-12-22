"""Create the small artificial input files used by the tests on GitHub.

The numbers are invented (round prices, seeded random walk). They are not market data.
Run from the project folder: python tests/fixtures/make_samples.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
START_LEVELS = {"y1": 4.0, "y2": 4.2, "y5": 4.8, "y10": 5.3}


def main():
    dates = pd.bdate_range("2026-01-05", periods=80).strftime("%Y-%m-%d")
    rng = np.random.default_rng(seed=1)

    # One common daily shock (5 bp) plus a small own shock per tenor (1 bp).
    common = rng.normal(0, 0.05, len(dates))
    yields = pd.DataFrame({"date": dates})
    for name, level in START_LEVELS.items():
        yields[name] = (level + np.cumsum(common + rng.normal(0, 0.01, len(dates)))).round(4)
    yields.to_csv(HERE / "yields_pl_sample.csv", index=False, lineterminator="\n")

    # Same table in the layout of yields.json, with one date before 2021 to be dropped.
    table = {"dates": ["2020-12-31", *yields["date"]]}
    for name, level in START_LEVELS.items():
        table[name] = [level, *yields[name]]
    # One monthly curve in the layout of the "snaps" table.
    tenors = [0.25, 0.5, *range(1, 11)]
    snapshot = {
        "date": yields["date"][0],
        "pl_tenors": tenors,
        "pl_curve": [round(3.9 + 0.15 * t, 4) for t in tenors],
        "bonds": [{"name": "DS1034", "ytm": 7.1}, {"name": "DS1035", "ytm": 7.2}],
    }
    sample = {"ts_daily": table, "snaps": [snapshot]}
    (HERE / "yields_sample.json").write_text(json.dumps(sample), encoding="utf-8")

    bund = pd.DataFrame({"date": dates})
    bund["y10"] = (2.5 + np.cumsum(rng.normal(0, 0.03, len(dates)))).round(2)
    bund.to_csv(HERE / "yields_de_sample.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
