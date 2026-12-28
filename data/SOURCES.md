# Data sources

| File | Content | Source | Retrieved | In the repository |
| --- | --- | --- | --- | --- |
| `portfolio.csv` | 6 bond series, coupons, maturities, quantities | Ministry of Finance, [list of benchmark issues](https://www.gov.pl/web/finanse/lista-emisji-bazowych); quantities are hypothetical | 2026-12-22 | yes |
| `quotes.csv` | clean prices and yields of all 18 fixed-coupon series (PS, DS, WS), second fixing of 2026-11-20; series outside the portfolio are used only to build the curve | [Treasury BondSpot Poland fixing](https://www.bondspot.pl/fixing_obligacji); coupons and maturities from the Ministry of Finance list above | 2026-12-22 | no; the page shows prices of the 6 bonds in the portfolio, with the consent of BondSpot S.A. of 2026-12-28 |
| `quotes_2026-12-21.csv` | the same 18 series at the second fixing of 2026-12-21, exactly 21 trading days later; used only to compare the actual change in value with the model | as above | 2026-12-23 | no; the page shows only results calculated from it |
| `yields_pl.csv` | daily zero-coupon yields for 1, 2, 5 and 10 years since 2021 | Marcin Dec, [Yield Cartography](https://yieldcartography.pages.dev/curves/), for academic and personal use | 2026-12-22 | no |
| `yields.json` | the downloaded file behind `yields_pl.csv`; its table `snaps` has the whole curve of 2026-11-20 (0.25 to 10 years), used only to compare with our own curve, and BondSpot fixing yields of single bonds: DS1035 on 2026-02-27 and 2026-03-31 is used to split the March 2026 move | as above | 2026-12-22 | no |
| `wig20.csv` | daily closes of the WIG20 index (ISIN PL9999999987) from 2021-01-04 to 2026-11-20, used only to compare weekly changes with the portfolio | Warsaw Stock Exchange (GPW), [archive of quotations](https://www.gpw.pl/archiwum-notowan) | 2026-12-24 | no |
| `wig20.xls` | the downloaded file behind `wig20.csv`, with the full history since 1994 | as above | 2026-12-24 | no |
| `yields_de.csv` | daily yield of the current 10-year Bund since 2021 | Source: Deutsche Bundesbank, series [BBSSY.D.REN.EUR.A630.000000WT1010.A](https://statistiken.bundesbank.de/statistiken-en/timeseries/BBSSY/D.REN.EUR.A630.000000WT1010.A) | 2026-12-22 | yes |

Suggested citation for the Polish curve: Dec, M. (2026). Parsimonious Yield Curve Modeling in
Less-Liquid Markets. FAME|GRAPE Working Paper #53.

## How to refresh the files

1. Open https://yieldcartography.pages.dev/data/delayed/yields.json and save it as `data/yields.json`.
2. Open the Bundesbank series above, choose the full observation period, export it as CSV and save
   it as `data/bbk.csv`. Columns used: `TIME_PERIOD` (date), `OBS_VALUE` (yield in percent) and
   `BBK_ID` (series, checked). Days without data have `.` or an empty value and are skipped.
3. Download the history of WIG20 from the archive above and save it as `data/wig20.xls`. Open it in
   Excel and save the columns `Data` and `Kurs zamknięcia` for the period in the table as
   `data/wig20.csv`, with the headers `date` (YYYY-MM-DD) and `close` (decimal point). The project
   does not read the old `.xls` format, because that needs an extra package.
4. Run `python -m bondrisk.data`. It writes `yields_pl.csv` and `yields_de.csv` and checks
   all inputs. The downloaded files stay local.

The automated tests on GitHub do not use licensed data. They run on small artificial files in
`tests/fixtures/`.
