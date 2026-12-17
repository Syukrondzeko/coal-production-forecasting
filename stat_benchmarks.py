"""Statistical benchmarks (SARIMA and ETS) on the same test months and 12-month horizon as the LSTM.

Orders are chosen by AIC on the training period only (Jan 1973 - Jan 2020). Test accuracy is one-step-ahead,
with the parameters fixed at their training estimates (as for the LSTM). The 12-month forecast refits the chosen
specification on the full modelling window (Jan 1973 - Apr 2025) and forecasts May 2025 - Apr 2026.
"""
import itertools, json, time, warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from coal_forecast import config as C
from coal_forecast.data import load_series
from coal_forecast.model import rmse, mape

warnings.filterwarnings("ignore")
df = load_series()
y = pd.Series(df.Production.to_numpy(float), index=pd.DatetimeIndex(df.Date, freq="MS"))
n_test = int(round(len(y) * C.TEST_FRAC)); n_train = len(y) - n_test
ytr, yte = y.iloc[:n_train], y.iloc[n_train:]
full = pd.read_csv(C.DATA_FULL, parse_dates=["Date"]).set_index("Date").Production
fdates = pd.date_range(pd.Timestamp(C.END) + pd.offsets.MonthBegin(1), periods=C.HORIZON, freq="MS")
act = full.reindex(fdates).to_numpy(float)
out = {}

# ---- SARIMA: (p,1,q)(P,D,Q)12, p,q in 0..2, P,Q in 0..1, D in 0..1, chosen by AIC on training ----
t0 = time.perf_counter(); best = None
for p, q, P, D, Q in itertools.product(range(3), range(3), range(2), range(2), range(2)):
    try:
        r = SARIMAX(ytr, order=(p, 1, q), seasonal_order=(P, D, Q, 12)).fit(disp=False)
    except Exception:
        continue
    if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
        best = (r.aic, (p, 1, q), (P, D, Q, 12), r)
aic, order, sorder, r = best
one = r.apply(y).get_prediction(start=n_train, dynamic=False).predicted_mean.to_numpy()
rf = SARIMAX(y, order=order, seasonal_order=sorder).fit(disp=False)
fc = rf.forecast(C.HORIZON).to_numpy()
out["SARIMA"] = dict(order=list(order), seasonal_order=list(sorder), aic=aic,
                     test=dict(rmse=rmse(yte.to_numpy(), one), mape=mape(yte.to_numpy(), one)), test_pred=one.tolist(),
                     forecast=dict(rmse=rmse(act, fc), mape=mape(act, fc)), forecast_values=fc.tolist(),
                     seconds=time.perf_counter() - t0)

# ---- ETS: error/trend/seasonal combinations, chosen by AIC on training ----
t0 = time.perf_counter(); best = None
for err, trend, damped, seas in [(e, t, d, s) for e in ("add", "mul") for t, d in ((None, False), ("add", False), ("add", True))
                                 for s in ("add", "mul")]:
    try:
        r = ETSModel(ytr, error=err, trend=trend, damped_trend=damped, seasonal=seas, seasonal_periods=12).fit(disp=False)
    except Exception:
        continue
    if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
        best = (r.aic, dict(error=err, trend=trend, damped_trend=damped, seasonal=seas), r)
aic, spec, r = best
sm = ETSModel(y, seasonal_periods=12, **spec).smooth(r.params)        # parameters fixed at training estimates
one = sm.fittedvalues.to_numpy()[n_train:]
rf = ETSModel(y, seasonal_periods=12, **spec).fit(disp=False)
fc = rf.forecast(C.HORIZON).to_numpy()
out["ETS"] = dict(spec=spec, aic=aic,
                  test=dict(rmse=rmse(yte.to_numpy(), one), mape=mape(yte.to_numpy(), one)), test_pred=one.tolist(),
                  forecast=dict(rmse=rmse(act, fc), mape=mape(act, fc)), forecast_values=fc.tolist(),
                  seconds=time.perf_counter() - t0)

(C.ROOT / "outputs").mkdir(exist_ok=True)
json.dump(out, open(C.ROOT / "outputs" / "stat_benchmarks.json", "w"), indent=1)
for k, v in out.items():
    print(k, v.get("order", v.get("spec")), v.get("seasonal_order", ""), "test", {a: round(b, 2) for a, b in v["test"].items()},
          "12m", {a: round(b, 2) for a, b in v["forecast"].items()}, f"{v['seconds']:.0f}s")
