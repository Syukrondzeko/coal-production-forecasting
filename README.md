# Monthly U.S. coal production: LSTM hyperparameter search

Code, data and run logs for tuning LSTM forecasters of monthly U.S. coal production with grid search, random
search, a genetic algorithm (GA) and particle swarm optimization (PSO), and for comparing the tuned networks
with naive, seasonal naive, SARIMA and ETS forecasts.

## Data

| | |
|---|---|
| Source | U.S. Energy Information Administration (EIA), *Monthly Energy Review*, Table 6.1, series `CLPRPUS` (coal production), https://www.eia.gov/totalenergy/data/monthly/ |
| Unit | thousand short tons per month (1 short ton = 0.90718474 t) |
| Files | `data/raw/EIA_MER_T06_01_raw.csv` (downloaded 24 November 2026, used for all runs); `data/raw/EIA_MER_T06_01_raw_2026-12-18.csv` (later download, identical for every month up to September 2026) |
| Processed | `data/processed/us_coal_production_monthly_full.csv` (Date, Production), built by `prepare_data.py` |

EIA data are in the public domain; please cite EIA as the source. The code is released under the MIT licence (`LICENSE`). EIA revises recent months: in these
downloads, data up to December 2024 are final and data from January 2025 onwards are preliminary.

## Design

- **Modelling window:** January 1973 – April 2025 (628 months). The last 10% (February 2020 – April 2025,
  63 months) is the test period, never used for tuning or model selection.
- **Targets** (`TARGET`): `level` (production level) or `diff` (month-to-month change; forecast = previous
  month + predicted change).
- **Network:** 1–2 stacked LSTM layers, dropout, linear output; Adam, MSE loss, batch 32, up to 100 epochs,
  early stopping on validation loss (patience 10, best weights restored).
- **Fitness:** validation RMSE of the production forecast (thousand short tons).
- **Input lengths:** 12, 24 and 36 months; search seeds 0, 1, 2.
- **Protocols** (`PROTOCOL`, `SPACE_VARIANT`, `ACCOUNTING` in `coal_forecast/config.py`):

| Results folder | Settings | Validation and scaling | Search |
|---|---|---|---|
| `outputs/` | `PROTOCOL=r1` | last 10% of each model's training windows; min–max scaler fitted on all training months | grid search, GA, PSO; learning rate 0.0001–0.01; 36 proposals each |
| `outputs_r2/` | `PROTOCOL=r2` | the same 56 validation months (June 2015 – January 2020) for every model; scaler fitted on the months before them | as above |
| `outputs_r2/multiseed/` | `PROTOCOL=r2` | as above | best configuration of each search retrained with 5 fresh seeds (100–104) |
| `outputs_r3/` | `PROTOCOL=r2`, `SPACE_VARIANT=wide`, `ACCOUNTING=trained` | as above | grid search (48 points), random search, GA (6 × 8), PSO (6 × 8); learning rate 0.0001–0.1; each search runs until 48 distinct models are trained, and its first 48 proposals give the equal-proposal view; best configurations retrained with 5 fresh seeds; rolling-origin evaluation |

- **Search space:** hidden units 16–64, layers 1–2, dropout 0.2–0.3, learning rate on a log scale. Grid:
  hidden 16/40/64, layers 1/2, dropout 0.2/0.3, learning rate 0.0001/0.001/0.01 (and 0.1 in `outputs_r3/`).
  PSO: w = 0.7, c1 = c2 = 1.5, velocity limit 20% of each range. GA: tournament size 2, blend crossover 0.8,
  Gaussian mutation 0.2 per gene (sd 10% of the range), one elite. Repeated proposals are answered from a cache
  without retraining; every candidate of a search is trained with the same seed, so the cache changes cost, not results.
- **Benchmarks** (`stat_benchmarks.py`): naive, seasonal naive, SARIMA(p,1,q)(P,D,Q)12 and ETS chosen by AIC on
  the training months; one-step test forecasts with fixed parameters. `sarima_differencing.py` re-estimates SARIMA
  with the orders of differencing fixed before the AIC selection (ADF test for d, STL seasonal strength > 0.64 for D);
  `analyse_r3.py` uses these results when present.
- **Combinations and tests** (`combine_dm.py`): LSTM + ETS/SARIMA averages; Diebold–Mariano tests on squared
  errors with the Harvey–Leybourne–Newbold correction.
- **12-month forecast** (`refit_forecast.py`): the selected configuration retrained on January 1973 – April 2025
  and run recursively for May 2025 – April 2026.
- **Rolling origin** (`outputs_r3/roll/`): six yearly origins (May 2020 – May 2025). At each origin the LSTM is
  retrained and SARIMA/ETS are re-selected on the data before the origin; each forecasts the next 12 months one
  step ahead and 1–12 steps ahead.

## Layout

```
coal_forecast/       settings, data split and scaling, LSTM training, optimizers
prepare_data.py      raw EIA file -> processed monthly series
run_experiment.py    searches for one input length -> <out>/runs/*.json (+ .pt weights)
run_all.sh           the three input lengths in parallel, then summarize.py
summarize.py         result tables and summary.json
refit_forecast.py    retrain the selected configuration on all data, 12-month forecast
stat_benchmarks.py   SARIMA and ETS
combine_dm.py        forecast combinations and Diebold-Mariano tests
analyse_multiseed.py multi-seed re-evaluation summary
analyse_r3.py        widened-space runs: both budget views, selection, benchmarks, rolling origin -> outputs_r3/
sarima_differencing.py SARIMA with d and D fixed by tests before AIC selection
review_checks.py     Diebold-Mariano details (Holm, absolute percentage errors, without 2020), LSTM refit on all
                     pre-test months, Spearman on RMSE, rolling origin by horizon -> outputs_r3/checks.json and
                     outputs_r3/monthly_forecasts.csv (monthly forecasts of every model)
kaggle_r2/, kaggle_r3/  build the Kaggle CPU scripts used for outputs_r2/ and outputs_r3/ (one session per input length)
```

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh                                 # PROTOCOL=r1, level target -> outputs/
TARGET=diff ./run_all.sh                     # PROTOCOL=r1, change target -> outputs/diff/
python kaggle_r3/build_kernel.py             # Kaggle scripts for outputs_r3/
QUICK=1 WORKDIR=/tmp/r3 SEQ_LEN=12 python kaggle_r3/kernel_L12/run_r3.py   # one-minute smoke test
```

Each run JSON stores the hyperparameters, validation and test errors, search time and the full search history
(one entry per proposal). Logs of every search are in the `logs/` folders.
