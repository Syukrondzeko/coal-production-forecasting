"""Forecast combination of the selected LSTM and ETS, and Diebold-Mariano tests on the test period.

Combination weight w (LSTM share) is chosen on the VALIDATION months only (mid-2015 - Jan 2020): the LSTM
validation predictions come from the selected search model, the ETS validation predictions from the ETS
specification chosen by AIC on training, fitted on the months before the validation period and run one step
ahead with fixed parameters. The equal-weight average (w = 0.5) needs no selection at all.
Diebold-Mariano: squared-error loss, h = 1, Harvey-Leybourne-Newbold small-sample correction, two-sided.

    TARGET=diff python combine_dm.py
"""
import json, os
os.environ.setdefault("TARGET", "diff")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.tsa.exponential_smoothing.ets import ETSModel  # noqa: E402
from coal_forecast import config as C  # noqa: E402
from coal_forecast.data import prepare  # noqa: E402
from coal_forecast.model import LSTMNet, evaluate, predict, inv, rmse, mape  # noqa: E402

fin = json.load(open(C.OUT / "summary.json"))["final"]; L = fin["seq_len"]
D = prepare(L); df = D["df"]
m = LSTMNet(fin["hidden"], fin["layers"], fin["dropout"])
m.load_state_dict(torch.load(C.OUT / "runs" / f"{fin['method'].replace(' ', '_')}_L{L}_s{fin['seed']}.pt")); m.eval()
ev = evaluate(m, D)
SB = json.load(open(C.ROOT / "outputs" / "stat_benchmarks.json"))
spec = SB["ETS"]["spec"]

y = pd.Series(df.Production.to_numpy(float), index=pd.DatetimeIndex(df.Date, freq="MS"))
n_train = D["n_train"]

# ---- validation months (the last n_val training targets) ----
n_val = len(D["yval"])
val_dates = pd.DatetimeIndex(D["dates_tr"][-n_val:])
lstm_val = D["bval"] + inv(D, predict(m, D["Xval"]))
act_val = D["bval"] + inv(D, D["yval"])
v0 = y.index.get_loc(val_dates[0])                              # first validation month
ets_fit = ETSModel(y.iloc[:v0], seasonal_periods=12, **spec).fit(disp=False)
ets_val = ETSModel(y.iloc[:n_train], seasonal_periods=12, **spec).smooth(ets_fit.params).fittedvalues
ets_val = ets_val.reindex(val_dates).to_numpy()
W = np.round(np.arange(0, 1.0001, 0.05), 2)
val_rmse = {float(w): rmse(act_val, w * lstm_val + (1 - w) * ets_val) for w in W}
w_star = min(val_rmse, key=val_rmse.get)

# ---- test months ----
act = ev["te"]["y"]; lstm = ev["te"]["yhat"]
ets = np.array(SB["ETS"]["test_pred"]); sar = np.array(SB["SARIMA"]["test_pred"])
v = y.to_numpy(); nte = len(act)
naive = v[n_train - 1:-1]; snaive = v[n_train - 12:len(v) - 12]
assert len(naive) == len(snaive) == len(ets) == nte
comb_eq = 0.5 * lstm + 0.5 * ets; comb_w = w_star * lstm + (1 - w_star) * ets
P = {"LSTM (selected)": lstm, "ETS": ets, "SARIMA": sar, "Naive": naive, "Seasonal naive": snaive,
     "LSTM + ETS, equal weights": comb_eq, f"LSTM + ETS, w = {w_star:.2f}": comb_w,
     "LSTM + SARIMA, equal weights": 0.5 * lstm + 0.5 * sar}
test = {k: dict(rmse=rmse(act, p), mape=mape(act, p)) for k, p in P.items()}


def dm(e1, e2, h=1):
    d = e1 ** 2 - e2 ** 2; n = len(d)
    gam = [np.mean((d[k:] - d.mean()) * (d[:n - k] - d.mean())) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    s = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))


E = {k: act - p for k, p in P.items()}
pairs = [("LSTM (selected)", "Naive"), ("LSTM (selected)", "Seasonal naive"), ("LSTM (selected)", "SARIMA"),
         ("LSTM (selected)", "ETS"), ("SARIMA", "ETS"), ("LSTM + ETS, equal weights", "ETS"),
         ("LSTM + ETS, equal weights", "LSTM (selected)"), (f"LSTM + ETS, w = {w_star:.2f}", "ETS"),
         (f"LSTM + ETS, w = {w_star:.2f}", "LSTM (selected)"), ("LSTM + SARIMA, equal weights", "LSTM (selected)"),
         ("LSTM + SARIMA, equal weights", "SARIMA")]
DM = [dict(a=a, b=b, stat=dm(E[a], E[b])[0], p=dm(E[a], E[b])[1]) for a, b in pairs]

# ---- 12-month forecast (refitted LSTM and ETS) ----
F = pd.read_csv(C.OUT / "table4_forecast_refit.csv")
a12 = F.Actual.to_numpy(); last_obs = v[-1]; l12 = F.Forecast.to_numpy(); e12 = np.array(SB["ETS"]["forecast_values"])
fc12 = {"LSTM (refitted)": l12, "ETS": e12, "SARIMA": np.array(SB["SARIMA"]["forecast_values"]),
        "Seasonal naive": F.Seasonal_naive.to_numpy(), "LSTM + ETS, equal weights": 0.5 * l12 + 0.5 * e12,
        f"LSTM + ETS, w = {w_star:.2f}": w_star * l12 + (1 - w_star) * e12,
        "LSTM + SARIMA, equal weights": 0.5 * l12 + 0.5 * np.array(SB["SARIMA"]["forecast_values"]),
        "Naive": np.full(12, last_obs)}
f12 = {k: dict(rmse=rmse(a12, p), mape=mape(a12, p)) for k, p in fc12.items()}

out = dict(w_star=w_star, val_rmse_by_w=val_rmse, val_rmse_lstm=val_rmse[1.0], val_rmse_ets=val_rmse[0.0],
           test=test, dm=DM, forecast12=f12, forecast12_values={k: v.tolist() for k, v in fc12.items()})
json.dump(out, open(C.OUT / "combine_dm.json", "w"), indent=1)
print("w* =", w_star, "val RMSE LSTM", round(val_rmse[1.0], 1), "ETS", round(val_rmse[0.0], 1), "w*", round(val_rmse[w_star], 1))
print(pd.DataFrame(test).T.round(2)); print(pd.DataFrame(DM).round(4)); print(pd.DataFrame(f12).T.round(2))
