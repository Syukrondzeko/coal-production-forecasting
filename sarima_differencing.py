"""SARIMA re-estimated with the orders of differencing fixed before AIC selection (Hyndman & Athanasopoulos, 2021,
Sections 9.5-9.6), because AIC values are not comparable between differently differenced series.

d: augmented Dickey-Fuller test, differencing until a unit root is rejected at 5% (levels with constant and trend,
   differences with constant). KPSS p-values are stored as well: KPSS rejects level stationarity but is borderline on the
   first differences (p 0.02-0.05, a slowly changing drift) and would add a second difference, which gave unstable
   multi-step forecasts in a check, so the ADF rule is used.
D: 1 if the seasonal strength F_s of an STL decomposition exceeds 0.64, else 0 (as R feasts::unitroot_nsdiffs).
p, q in 0..2 and P, Q in 0..1 are then chosen by AIC with d and D fixed, on every estimation window: the months
before the test period (January 1973 - January 2020) and the months before each of the six rolling origins.
Forecasts as before: one step ahead with the parameters fixed, and 1-12 months ahead from each rolling origin.

Writes outputs/stat_benchmarks_sarima_fixed_d.json and outputs_r3/roll/stat_rolling_sarima_fixed_d.json (ETS copied
unchanged from the original files); analyse_r3.py uses these files when they exist.
"""
import itertools, json, time, warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")
FULL = pd.read_csv("data/processed/us_coal_production_monthly_full.csv", parse_dates=["Date"]).set_index("Date").Production
y = pd.Series(FULL.loc["1973-01-01":"2026-04-01"].to_numpy(float), index=pd.date_range("1973-01-01", "2026-04-01", freq="MS"))
NTR, NMOD = 565, 628                       # months before the test period; months up to April 2025


def ndiffs(x, alpha=0.05, max_d=2):
    x = np.asarray(x, float); tests = []
    for d in range(max_d + 1):
        pa = adfuller(x, regression="ct" if d == 0 else "c", autolag="AIC")[1]
        tests.append(dict(d=d, adf_p=float(pa), kpss_p=float(kpss(x, regression="c", nlags="auto")[1])))
        if pa < alpha:
            return d, tests
        x = np.diff(x)
    return max_d, tests


def seasonal_strength(x):
    r = STL(pd.Series(np.asarray(x, float), index=pd.date_range("1973-01-01", periods=len(x), freq="MS")),
            period=12, robust=True).fit()
    return float(max(0.0, 1 - np.var(r.resid) / np.var(r.seasonal + r.resid)))


def select(ytr):
    t0 = time.perf_counter()
    Fs = seasonal_strength(ytr); D = int(Fs > 0.64)
    base = np.diff(ytr.to_numpy(), 12) if D else ytr.to_numpy()
    d, tests = ndiffs(base)
    best = None
    for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2)):
        try:
            r = SARIMAX(ytr, order=(p, d, q), seasonal_order=(P, D, Q, 12)).fit(disp=False)
        except Exception:
            continue
        if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
            best = (r.aic, (p, d, q), (P, D, Q, 12), r)
    return dict(Fs=Fs, d=d, D=D, unit_root_tests=tests, aic=best[0], order=list(best[1]), seasonal_order=list(best[2]),
                seconds=time.perf_counter() - t0), best[3]


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
def mape(a, b): a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.abs((a - b) / a)) * 100)


# test period: selected and estimated on January 1973 - January 2020, one step ahead with fixed parameters
ymod = y.iloc[:NMOD]
info, r = select(ymod.iloc[:NTR])
one = r.apply(ymod).get_prediction(start=NTR, dynamic=False).predicted_mean.to_numpy()
yte = ymod.iloc[NTR:].to_numpy()
SB = json.load(open("outputs/stat_benchmarks.json"))
SB["SARIMA"] = dict(info, test=dict(rmse=rmse(yte, one), mape=mape(yte, one)), test_pred=one.tolist())
json.dump(SB, open("outputs/stat_benchmarks_sarima_fixed_d.json", "w"), indent=1)
print("test period", {k: v for k, v in SB["SARIMA"].items() if k != "test_pred"}, flush=True)

# rolling origins
ST = json.load(open("outputs_r3/roll/stat_rolling.json"))
for s in ST:
    o = y.index.get_loc(pd.Timestamp(s["origin"])); y12 = y.iloc[:o + 12]
    info, r = select(y.iloc[:o])
    s["SARIMA"] = dict(info, one_step=r.apply(y12).get_prediction(start=o, dynamic=False).predicted_mean.to_numpy().tolist(),
                       multi=r.forecast(12).to_numpy().tolist())
    print(s["origin"], {k: v for k, v in s["SARIMA"].items() if k not in ("one_step", "multi")},
          "multi MAPE", round(mape(s["actual"], s["SARIMA"]["multi"]), 2), flush=True)
json.dump(ST, open("outputs_r3/roll/stat_rolling_sarima_fixed_d.json", "w"))
