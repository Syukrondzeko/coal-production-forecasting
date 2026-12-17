"""Build the result tables and summary.json from <out>/runs/*.json."""
import json, glob
import numpy as np
import pandas as pd
import torch
from coal_forecast import config as C
from coal_forecast.data import prepare
from coal_forecast.model import LSTMNet, evaluate, forecast, rmse, mape

import os, pathlib
OUT = pathlib.Path(os.environ.get("OUT_DIR", C.OUT)); ORDER = ["Grid search", "GA", "PSO"]
runs = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / os.environ.get("RUNS", "runs") / "*.json")))]
def _ttb(r):  # elapsed time and evaluation index at which the final best validation RMSE was first reached
    H = r["history"]; i = next(j for j, h in enumerate(H) if h["best_so_far"] <= r["val_rmse"] + 1e-12)
    return dict(eval_to_best=i + 1, time_to_best_s=H[i]["elapsed"])
R = pd.DataFrame([{k: r[k] for k in ("method", "seq_len", "seed", "val_rmse", "search_time_s", "unique_trainings")}
                  | {"total_epochs": r.get("total_epochs", np.nan)} | _ttb(r)
                  | {"train_rmse": r["train"]["rmse"], "train_mape": r["train"]["mape"],
                     "test_rmse": r["test"]["rmse"], "test_mape": r["test"]["mape"]} | r["hp"] for r in runs])
R.to_csv(OUT / "all_runs.csv", index=False)

# Table 2: per method & sequence length, the run with the lowest VALIDATION RMSE (no test peeking)
best = R.loc[R.groupby(["seq_len", "method"]).val_rmse.idxmin()]
best["method"] = pd.Categorical(best.method, ORDER); best = best.sort_values(["seq_len", "method"])
best.to_csv(OUT / "table2_best_configurations.csv", index=False)

# Table 3: robustness over seeds (mean, sd) for test MAPE and search time
agg = R.groupby(["seq_len", "method"]).agg(runs=("seed", "count"),
        val_rmse_mean=("val_rmse", "mean"), test_mape_mean=("test_mape", "mean"), test_mape_sd=("test_mape", "std"),
        test_mape_min=("test_mape", "min"), test_mape_max=("test_mape", "max"),
        time_mean=("search_time_s", "mean"), time_sd=("search_time_s", "std"),
        unique_mean=("unique_trainings", "mean"), epochs_mean=("total_epochs", "mean"),
        eval_to_best_mean=("eval_to_best", "mean"), time_to_best_mean=("time_to_best_s", "mean")).reset_index()
agg.to_csv(OUT / "table3_robustness.csv", index=False)

# seasonal naive benchmark on the same test months
df = prepare(12)["df"]; v = df.Production.to_numpy(); nte = int(round(len(v) * C.TEST_FRAC))
sn = dict(rmse=rmse(v[-nte:], v[-nte - 12:-12]), mape=mape(v[-nte:], v[-nte - 12:-12]))

# final model = lowest validation RMSE over every run
fin = R.loc[R.val_rmse.idxmin()]
L = int(fin.seq_len); D = prepare(L)
m = LSTMNet(int(fin.hidden), int(fin.layers), float(fin.dropout))
m.load_state_dict(torch.load(OUT / os.environ.get("RUNS", "runs") / f"{fin.method.replace(' ', '_')}_L{L}_s{int(fin.seed)}.pt")); m.eval()
ev = evaluate(m, D)

# 12-month forecast vs. actual EIA data published after the modelling window
full = pd.read_csv(C.DATA_FULL, parse_dates=["Date"])
fc = forecast(m, D, L, C.HORIZON)
fdates = pd.date_range(pd.Timestamp(C.END) + pd.offsets.MonthBegin(1), periods=C.HORIZON, freq="MS")
act = full.set_index("Date").Production.reindex(fdates).to_numpy()
F = pd.DataFrame({"Date": fdates.strftime("%B %Y"), "Forecast": fc, "Actual": act,
                  "APE_%": np.abs(act - fc) / act * 100})
F.to_csv(OUT / "table4_forecast_vs_actual.csv", index=False)
fsn = full.set_index("Date").Production.reindex(fdates - pd.DateOffset(years=1)).to_numpy()

summary = dict(final=dict(method=fin.method, seq_len=L, seed=int(fin.seed), hidden=int(fin.hidden),
                          layers=int(fin.layers), dropout=float(fin.dropout), lr=float(fin.lr),
                          val_rmse=float(fin.val_rmse), train=dict(rmse=ev["tr"]["rmse"], mape=ev["tr"]["mape"]),
                          test=dict(rmse=ev["te"]["rmse"], mape=ev["te"]["mape"])),
               seasonal_naive_test=sn,
               forecast=dict(rmse=rmse(act, fc), mape=mape(act, fc),
                             seasonal_naive_rmse=rmse(act, fsn), seasonal_naive_mape=mape(act, fsn)),
               split=dict(train=f"{df.Date.iloc[0]:%b %Y}-{df.Date.iloc[len(v)-nte-1]:%b %Y}",
                          test=f"{df.Date.iloc[len(v)-nte]:%b %Y}-{df.Date.iloc[-1]:%b %Y}", n_test=nte,
                          train_mean=float(v[:-nte].mean()), test_mean=float(v[-nte:].mean())))
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)

pd.set_option("display.width", 200)
print(best[["seq_len", "method", "seed", "hidden", "layers", "dropout", "lr", "val_rmse", "train_rmse", "test_rmse", "train_mape", "test_mape", "search_time_s"]].round(4).to_string(index=False))
print(agg.round(3).to_string(index=False))
print(json.dumps(summary, indent=1)); print(F.round(2).to_string(index=False))
