# Polish bond risk

[![tests](https://github.com/pawel-liszewski/polish-bond-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/pawel-liszewski/polish-bond-risk/actions/workflows/tests.yml)

Python code that measures the interest rate risk of a made-up portfolio of six Polish Treasury bonds and builds an interactive dashboard from the results.

I'm a management student at SGGW in Warsaw. I started this project after I found out that Treasury bonds also trade on an exchange and that their return is more than the coupon. I wanted to see where the return comes from and how much you can lose.

The portfolio is hypothetical, and none of this is investment advice.

## Results

[Open the dashboard](https://pawel-liszewski.github.io/polish-bond-risk/)

[![When yields rise by 1 percentage point, the portfolio loses PLN 21,984, and the longest bond loses the most](docs/preview.png)](https://pawel-liszewski.github.io/polish-bond-risk/)

The portfolio has 100 units of each bond and was worth PLN 601,588 on 20 November 2026.

- If all yields rise by 1 percentage point, it loses PLN 21,984 (3.65%). The longest bond is 16% of the value and 29% of the risk.
- A repeat of March 2026 would cost PLN 21,778. The Polish 10-year yield rose by 94 basis points that month, and 34 of them were shared with Germany.
- If the curve doesn't move for a year, the portfolio earns 6.00%. Yields can rise by 1.84 percentage points before the result falls to zero.
- In 95% of the monthly periods since 2021 the loss would have been smaller than PLN 21,370 (VaR). In the worst 5% it would have been PLN 28,929 on average (expected shortfall).
- The daily VaR failed on 60 of 1,222 days, and I expected 63.
- Over one real month the portfolio gained PLN 9,274, and the model couldn't explain PLN 73 of it.
- In the ten worst weeks for WIG20 the portfolio gained five times, so I can't say that these bonds protect you when stocks fall.

## What it calculates

| Module | Question | How |
| --- | --- | --- |
| `pricing` | What does a bond cost and what does it yield? | accrued interest, clean and dirty price, yield to maturity |
| `risk` | How hard does the price fall when yields rise? | duration, convexity, DV01 |
| `curve` | What does the Polish state pay for loans of different lengths? | spot rates bootstrapped from 18 bonds, forward rates |
| `scenarios` | What if yields change? | full repricing for parallel moves, steepening and flattening, a replay of March 2026, the spread to German Bunds |
| `returns` | Where does a one-year return come from? | coupon, pull to par, roll-down and yield change, plus the break-even |
| `var` | How bad can a month get? | VaR and expected shortfall from a historical simulation, a backtest of the daily VaR |
| `explain` | Does the model explain a real month? | P&L explain between two fixings |
| `equity` | Do these bonds protect you when stocks fall? | correlation with WIG20 and the ten worst weeks for the index |

`summary` collects single numbers, and `dashboard` calculates everything again and writes one HTML file. The JavaScript on the page has no calculations. It only shows numbers that Python has prepared.

## How to run it

You need Python 3.12 or newer.

```
pip install -r requirements.txt
pytest
```

The tests work without any downloads. Some of them are skipped then, because they need data that I don't have permission to share.

To build the dashboard, first get the input files. [data/SOURCES.md](data/SOURCES.md) lists them and says where they come from. Then run:

```
python -m bondrisk.data
python -m bondrisk.dashboard
```

The tables and `dashboard.html` land in `output/`. The public page is `docs/index.html`, a copy of that file.

## How I checked it

- The formulas are tested against small examples with known answers, such as a 3-year bond with a 5% coupon.
- Duration, convexity and DV01 are calculated in two ways: from the formula and from repricing the bond.
- My yields are compared with the official fixing, and my curve with an independent one.
- The daily VaR is tested on every day of my data since 2022, always with data from before that day.
- One real month of price changes is split into its sources, and the page shows how much the model can't explain.
- The main results are calculated again by [a separate script](checks/independent_check.py) that uses nothing from the project code. It needs the input files too.
- Errors were put into the code on purpose to see if the tests catch them. When one got through, a test was added or corrected.
- I set the limits for the curve and the real month, and the rule for the WIG20 question, before I saw the results.

Before the page is built, the code also checks whether the sentences that depend on the data are still true. If a sentence like "the longest bond has the smallest break-even" stops being true, the build stops.

## Assumptions

- Every bond pays a fixed coupon once a year and has a face value of PLN 1,000.
- A trade settles two working days after the valuation day (T+2). Accrued interest is counted up to that day, and the time to each payment is counted from it.
- The time to a payment is the number of days divided by 365, a simplification of the ACT/ACT convention. Accrued interest uses the real length of the coupon period.
- The curve is flat before the maturity of the shortest bond.
- The history of Polish rates comes from Nelson-Siegel-Svensson curves that their author fitted to BondSpot fixings and the central bank's rate. I use them as they are.
- A month in VaR is 21 trading days.

## What to keep in mind

**VaR**

- My history starts in 2021, and most of the worst months come from 2022. Without that year the VaR would be much lower.
- The monthly windows overlap, so the worst results come from a few periods and aren't independent of each other.
- The backtest covers the daily VaR and says nothing about the monthly one. The number of failures is about right, but they come in clusters, because a 250-day window reacts slowly when the market gets nervous.
- A quick formula based on DV01 gives a lower VaR than the simulation. It ignores the average rise in yields since 2021, and large rises were more frequent than in a normal distribution.
- Four days with a sudden jump in the yield history, reversed the next day, don't change the picture. Without them the VaR is slightly higher.

**Yield curve**

- Rates between two bonds lie on a straight line, and the curve ends with the longest bond.
- Bootstrapping matches every price exactly, so a bond that is slightly cheap or expensive bends the forward rates. That's where their largest dip comes from.

**One-year return and P&L explain**

- In the real month the line between roll-down and yield change is uncertain. Their sum is exact.
- The roll-down of the shortest bond depends on the shortest rate, and the curve is flat there.
- One month is an example. It doesn't prove that the model works.

**Bonds and WIG20**

- WIG20 is a price index, so it has no dividends.
- By the rule I set, the ten worst weeks don't settle the question. The correlation of the whole history comes mostly from 2022.

The code doesn't cover taxes, transaction costs, credit risk or bonds with a variable coupon, and it doesn't reinvest coupons.

## Data

| Source | Used for |
| --- | --- |
| Treasury BondSpot Poland fixing | bond prices and yields |
| Polish Ministry of Finance | coupons and maturities |
| Marcin Dec, Yield Cartography | history of Polish rates, independent curve |
| Deutsche Bundesbank | 10-year Bund yields |
| Warsaw Stock Exchange | WIG20 closing values |

The dashboard shows the prices of the six bonds in the portfolio. They come from BondSpot S.A. and are shown with the company's consent. The files with fixing prices, the history of Polish rates and index values aren't in this repository, because I don't have permission to pass them on.

Suggested citation for the Polish curve: Dec, M. (2026). *Parsimonious Yield Curve Modeling in Less-Liquid Markets*. FAME|GRAPE Working Paper #53.

## How it was made

I chose the scope, the rules and the limits, and I accepted every stage before the next one started. I designed the methodology with the help of AI (Claude), and Claude Code wrote the code.

## Licence

The code is under the [MIT licence](LICENSE). It doesn't cover the data or the fonts. The Bund yields come from the Deutsche Bundesbank, and the fonts Archivo and Public Sans are under the SIL Open Font Licence, with the texts in `bondrisk/web/fonts/`.

Paweł Liszewski, [LinkedIn](https://www.linkedin.com/in/pawel-liszewski)
