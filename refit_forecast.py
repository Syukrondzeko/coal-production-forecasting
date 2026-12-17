"""Refit the selected configuration on the full modelling window (Jan 1973 - Apr 2025) and forecast
May 2025 - Apr 2026, then compare with EIA actuals and the seasonal-naive forecast.

The configuration (method, sequence length, hyperparameters) comes from outputs/summary.json, i.e. it was
chosen by validation RMSE only. The forecast months are never used for fitting or selection.
Early stopping uses the last 10% of windows of the full window, as in the search.
"""
import json
import numpy as np
import pandas as pd
import torch
from coal_forecast import config as C
from coal_forecast.data import prepare
from coal_forecast.model import train, forecast, rmse, mape

torch.set_num_threads(4)
S = json.load(open(C.OUT / "summary.json"))
f = S["final"]; L = f["seq_len"]
hp = dict(hidden=f["hidden"], layers=f["layers"], dropout=f["dropout"], lr=f["lr"])
C.TEST_FRAC = 0.0
D = prepare(L)                                   # scaler + windows over all 628 months
full = pd.read_csv(C.DATA_FULL, parse_dates=["Date"]).set_index("Date").Production
fdates = pd.date_range(pd.Timestamp(C.END) + pd.offsets.MonthBegin(1), periods=C.HORIZON, freq="MS")
act = full.reindex(fdates).to_numpy()
sn = full.reindex(fdates - pd.DateOffset(years=1)).to_numpy()

rows, fcs = [], []
for seed in C.SEEDS:
    m, ep = train(hp, D, seed)
    fc = forecast(m, D, L, C.HORIZON); fcs.append(fc)
    rows.append(dict(seed=seed, epochs=ep, rmse=rmse(act, fc), mape=mape(act, fc)))
R = pd.DataFrame(rows)
sel = fcs[C.SEEDS.index(f["seed"])]
F = pd.DataFrame({"Date": fdates.strftime("%B %Y"), "Forecast": sel, "Actual": act, "APE_%": np.abs(act - sel) / act * 100,
                  "Seasonal_naive": sn})
F.to_csv(C.OUT / "table4_forecast_refit.csv", index=False)
res = dict(config=f, refit_seed=f["seed"], refit=dict(rmse=rmse(act, sel), mape=mape(act, sel)),
           refit_all_seeds=rows, seasonal_naive=dict(rmse=rmse(act, sn), mape=mape(act, sn)),
           no_refit=S["forecast"])
json.dump(res, open(C.OUT / "forecast_refit.json", "w"), indent=1)

print(R.round(2).to_string(index=False)); print(json.dumps({k: res[k] for k in ("refit", "seasonal_naive")}, indent=1))
print(F.round(1).to_string(index=False))
