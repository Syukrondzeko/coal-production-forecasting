"""Rolling-origin SARIMA and ETS: at every origin, specification chosen by AIC on the data before the origin
(same candidate sets as stat_benchmarks.py), then 12 one-step forecasts with fixed parameters and a 1-12 step forecast."""
import itertools, json, os, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")
QUICK = os.environ.get("QUICK") == "1"
WORK = Path(os.environ["R3_WORK"]); T0 = float(os.environ["R3_T0"])
from coal_forecast.data import load_series
ORIGINS = json.load(open(WORK / "outputs_r3" / "origins.json"))
full = load_series(end="2026-04-01")
y = pd.Series(full.Production.to_numpy(float), index=pd.DatetimeIndex(full.Date, freq="MS"))
sar_grid = list(itertools.product(range(3), range(3), range(2), range(2), range(2)))
if QUICK:
    sar_grid, ORIGINS = sar_grid[:2], ORIGINS[-1:]
out = []
for org in ORIGINS:
    o = y.index.get_loc(pd.Timestamp(org)); ytr, y12 = y.iloc[:o], y.iloc[:o + 12]
    t0 = time.perf_counter(); best = None
    for p, q, P, D, Q in sar_grid:
        try:
            r = SARIMAX(ytr, order=(p, 1, q), seasonal_order=(P, D, Q, 12)).fit(disp=False)
        except Exception:
            continue
        if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
            best = (r.aic, (p, 1, q), (P, D, Q, 12), r)
    aic, order, sorder, r = best
    s_one = r.apply(y12).get_prediction(start=o, dynamic=False).predicted_mean.to_numpy()
    s_multi = r.forecast(12).to_numpy(); s_sec = time.perf_counter() - t0
    t0 = time.perf_counter(); best = None
    for err, trend, damped, seas in [(e, t, d, s) for e in ("add", "mul") for t, d in ((None, False), ("add", False), ("add", True))
                                     for s in ("add", "mul")]:
        try:
            re = ETSModel(ytr, error=err, trend=trend, damped_trend=damped, seasonal=seas, seasonal_periods=12).fit(disp=False)
        except Exception:
            continue
        if np.isfinite(re.aic) and (best is None or re.aic < best[0]):
            best = (re.aic, dict(error=err, trend=trend, damped_trend=damped, seasonal=seas), re)
    eaic, spec, re = best
    e_one = ETSModel(y12, seasonal_periods=12, **spec).smooth(re.params).fittedvalues.to_numpy()[o:o + 12]
    e_multi = re.forecast(12).to_numpy(); e_sec = time.perf_counter() - t0
    out.append(dict(origin=org, actual=y12.iloc[o:].tolist(),
                    SARIMA=dict(order=list(order), seasonal_order=list(sorder), one_step=s_one.tolist(), multi=s_multi.tolist(), seconds=s_sec),
                    ETS=dict(spec=spec, one_step=e_one.tolist(), multi=e_multi.tolist(), seconds=e_sec)))
    print(f"eval origin {org}: SARIMA{order}{sorder} ({s_sec:.0f}s), ETS {spec} ({e_sec:.1f}s)", flush=True)
(WORK / "outputs_r3" / "roll").mkdir(parents=True, exist_ok=True)
(WORK / "outputs_r3" / "roll" / "stat_rolling.json").write_text(json.dumps(out))
print(f"DONE stat rolling at {time.time() - T0:.0f}s", flush=True)
