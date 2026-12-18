"""Additional checks of the widened-space results (writes outputs_r3/checks.json):

(A. The orders of differencing of SARIMA are fixed before AIC selection in sarima_differencing.py.)
B. Diebold-Mariano details on the test period: statistic, n, Holm-adjusted p-values, absolute-percentage-error loss,
   and sensitivity to the first months of the 2020 shock and to the three largest loss differences.
C. Selected LSTM refitted on all months before the test period (January 1973 - January 2020) with the number of
   epochs fixed at the best epoch of the selection runs (no validation or test data used to stop), five seeds.
D. Spearman rank correlation between validation RMSE and test RMSE (same metric on both sides).
E. Rolling origin: MAPE by forecast horizon, results without the first origin (May 2020, the 2020 shock), refit times.
F. Monthly forecasts of every model on the test period and over the rolling origin -> outputs_r3/monthly_forecasts.csv.
"""
import glob, json, os, warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.stats.multitest import multipletests

os.environ.setdefault("TORCH_THREADS", "2")
import torch
from torch import nn
from coal_forecast import config as C
from coal_forecast.model import LSTMNet

warnings.filterwarnings("ignore")
O = "outputs_r3"
FULL = pd.read_csv("data/processed/us_coal_production_monthly_full.csv", parse_dates=["Date"]).set_index("Date").Production
S3 = json.load(open(f"{O}/summary_r3.json")); SB = json.load(open("outputs/stat_benchmarks_sarima_fixed_d.json"))
y = pd.Series(FULL.loc["1973-01-01":"2025-04-01"].to_numpy(float), index=pd.date_range("1973-01-01", "2025-04-01", freq="MS"))
NTR = 565
out = {}


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
def mape(a, b): a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.abs((a - b) / a)) * 100)


def dm_d(d, h=1):
    """Diebold-Mariano with HLN correction on a loss differential d; h = 1, so the long-run variance is the
    sample variance of d (no autocovariance terms); t distribution with n - 1 degrees of freedom."""
    d = np.asarray(d, float); n = len(d)
    gam = [np.mean((d[k:] - d.mean()) * (d[:n - k] - d.mean())) for k in range(h)]
    s = d.mean() / np.sqrt((gam[0] + 2 * sum(gam[1:])) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))


# ---------------- B. Diebold-Mariano details on the test period
sel = S3["selected"]
run = json.load(open(f"{O}/diff/runs/{sel['method'].replace(' ', '_')}_L{sel['seq_len']}_s{sel['seed']}.json"))
cfg = next(c for c in run["configs"].values()
           if c["hp"] == {k: (int(v) if k in ("hidden", "layers") else v) for k, v in sel["hp"].items()})
yt = np.array(run["test_actual"]); yv = np.array(run["val_actual"]); tdates = pd.to_datetime(run["test_dates"])
lstm = np.mean([f["pred_test"] for f in cfg["fresh"]], 0); lstm_val = np.mean([f["pred_val"] for f in cfg["fresh"]], 0)
v = y.to_numpy(); nte = len(yt)
ets = np.array(SB["ETS"]["test_pred"]); sar = np.array(SB["SARIMA"]["test_pred"])
v0 = NTR - len(yv); spec = SB["ETS"]["spec"]
fit = ETSModel(y.iloc[:v0], seasonal_periods=12, **spec).fit(disp=False)
ets_val = ETSModel(y.iloc[:NTR], seasonal_periods=12, **spec).smooth(fit.params).fittedvalues.iloc[v0:NTR].to_numpy()
W = np.round(np.arange(0, 1.0001, 0.05), 2)
ws = min(W, key=lambda w: rmse(yv, w * lstm_val + (1 - w) * ets_val))
M = {"Naive": v[-nte - 1:-1], "Seasonal naive": v[-nte - 12:-12], "SARIMA": sar, "ETS": ets,
     "LSTM + ETS, equal weights": (lstm + ets) / 2, f"LSTM + ETS, w = {ws:.2f}": ws * lstm + (1 - ws) * ets,
     "LSTM + SARIMA, equal weights": (lstm + sar) / 2}
e0 = yt - lstm
first6 = np.arange(nte) >= 6                                   # drop February - July 2020
B = []
for k, p in M.items():
    e = yt - p
    dsq = e0 ** 2 - e ** 2                                     # > 0: the other model is better
    dape = np.abs(e0 / yt) - np.abs(e / yt)
    top3 = np.argsort(-np.abs(dsq))[:3]; keep = np.ones(nte, bool); keep[top3] = False
    B.append(dict(model=k, n=nte, mean_sq_diff=float(dsq.mean()), stat=dm_d(dsq)[0], p=dm_d(dsq)[1],
                  rmse_diff=rmse(yt, lstm) - rmse(yt, p), mape_diff=mape(yt, lstm) - mape(yt, p),
                  stat_ape=dm_d(dape)[0], p_ape=dm_d(dape)[1],
                  p_without_first6=dm_d(dsq[first6])[1], p_without_top3=dm_d(dsq[keep])[1],
                  top3_months=[str(tdates[i])[:7] for i in sorted(top3)]))
holm = multipletests([b["p"] for b in B], method="holm")[1]
holm_ape = multipletests([b["p_ape"] for b in B], method="holm")[1]
for b, h, ha in zip(B, holm, holm_ape):
    b["p_holm"] = float(h); b["p_ape_holm"] = float(ha)
c_e = yt - M["LSTM + ETS, equal weights"]; e_e = yt - ets
out["B_comb_vs_ets"] = dict(stat=dm_d(c_e ** 2 - e_e ** 2)[0], p=dm_d(c_e ** 2 - e_e ** 2)[1],
                            p_ape=dm_d(np.abs(c_e / yt) - np.abs(e_e / yt))[1])
out["B_dm_test"] = B; out["w_star"] = float(ws)
for b in B:
    print("B", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in b.items()}, flush=True)
print("B comb vs ETS", out["B_comb_vs_ets"])

# rolling origin, one month ahead: Holm over the eight reported comparisons
rs = S3["rolling"][S3["rolling_selected_tag"]]["dm_one_step"]
hr = multipletests([x["p"] for x in rs.values()], method="holm")[1]
out["B_rolling_holm"] = {k: dict(stat=x["stat"], p=x["p"], p_holm=float(h)) for (k, x), h in zip(rs.items(), hr)}
print("B rolling", json.dumps(out["B_rolling_holm"], indent=0))

# ---------------- C. selected LSTM refitted on all months up to January 2020, fixed epochs
torch.set_num_threads(2)
L = sel["seq_len"]; hp = {k: (int(x) if k in ("hidden", "layers") else x) for k, x in sel["hp"].items()}
d = np.diff(v)                                                 # d[t-1] = v[t] - v[t-1]
lo, hi = d[:NTR - 1].min(), d[:NTR - 1].max()                  # scaler on all changes before the test period
z = np.concatenate([[np.nan], (d - lo) / (hi - lo)])
tr_idx = np.arange(L + 1, NTR); te_idx = np.arange(NTR, len(v))
Xtr = np.stack([z[i - L:i] for i in tr_idx])[..., None].astype("float32"); ytr_ = z[tr_idx].astype("float32")
Xte = np.stack([z[i - L:i] for i in te_idx])[..., None].astype("float32")
Cres = []
for f in cfg["fresh"]:
    s = f["train_seed"]; ep_stop = f["epochs"]
    n_ep = ep_stop - C.PATIENCE if ep_stop < C.MAX_EPOCHS else C.MAX_EPOCHS   # epoch of the restored best weights
    torch.manual_seed(s); np.random.seed(s)
    m = LSTMNet(hp["hidden"], hp["layers"], hp["dropout"]); opt = torch.optim.Adam(m.parameters(), lr=hp["lr"])
    g = torch.Generator().manual_seed(s); X_, Y_ = torch.from_numpy(Xtr), torch.from_numpy(ytr_)
    for _ in range(n_ep):
        m.train(); perm = torch.randperm(len(X_), generator=g)
        for i in range(0, len(X_), C.BATCH):
            idx = perm[i:i + C.BATCH]; opt.zero_grad(); l = nn.functional.mse_loss(m(X_[idx]), Y_[idx]); l.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pr = m(torch.from_numpy(Xte)).numpy().astype(float)
    pred = v[te_idx - 1] + pr * (hi - lo) + lo
    Cres.append(dict(seed=s, epochs=n_ep, pred=pred.tolist(), mape=mape(yt, pred), rmse=rmse(yt, pred)))
    print("C", s, n_ep, round(Cres[-1]["mape"], 3), flush=True)
avg = np.mean([r["pred"] for r in Cres], 0)
ec = yt - avg
out["C_refit_all_pretest"] = dict(
    seeds=Cres, avg_mape=mape(yt, avg), avg_rmse=rmse(yt, avg), orig_avg_mape=mape(yt, lstm), orig_avg_rmse=rmse(yt, lstm),
    dm_vs_orig=dm_d(ec ** 2 - e0 ** 2), dm_vs_ets=dm_d(ec ** 2 - e_e ** 2),
    comb_ets_mape=mape(yt, (avg + ets) / 2), dm_comb_vs_refit=dm_d((yt - (avg + ets) / 2) ** 2 - ec ** 2))
print("C", {k: x for k, x in out["C_refit_all_pretest"].items() if k != "seeds"}, flush=True)

# ---------------- D. Spearman with the same metric
S = pd.read_csv(f"{O}/searches.csv"); P = S[S.view == "proposals"]
a = stats.spearmanr(P.search_val, P.test_rmse_search_seed); b = stats.spearmanr(P.ms_val_mean, P.ms_test_rmse_mean)
out["D_spearman_rmse"] = dict(single=dict(rho=a.statistic, p=a.pvalue), multiseed=dict(rho=b.statistic, p=b.pvalue))
print("D", out["D_spearman_rmse"])

# ---------------- E. rolling origin by horizon, without the first origin, refit times
tag = S3["rolling_selected_tag"]
RJ = [json.load(open(f)) for f in sorted(glob.glob(f"{O}/roll/{tag}_*.json"))]
ST = {x["origin"]: x for x in json.load(open(f"{O}/roll/stat_rolling_sarima_fixed_d.json"))}
act = np.array([r["actual"] for r in RJ])                                   # origins x 12
lm = np.array([np.mean([x["multi"] for x in r["runs"]], 0) for r in RJ])
lo_ = np.array([np.mean([x["one_step"] for x in r["runs"]], 0) for r in RJ])
em = np.array([ST[r["origin"]]["ETS"]["multi"] for r in RJ]); sm = np.array([ST[r["origin"]]["SARIMA"]["multi"] for r in RJ])
eo = np.array([ST[r["origin"]]["ETS"]["one_step"] for r in RJ]); so = np.array([ST[r["origin"]]["SARIMA"]["one_step"] for r in RJ])
ape = lambda f: np.abs(act - f) / act * 100
out["E_by_horizon"] = {k: ape(f).mean(0).tolist() for k, f in (("LSTM", lm), ("ETS", em), ("SARIMA", sm),
                                                                ("LSTM + ETS", (lm + em) / 2))}
k1 = slice(1, None)
out["E_without_2020"] = dict(
    n=int(act[k1].size),
    one_step={k: float(ape(f)[k1].mean()) for k, f in (("LSTM", lo_), ("ETS", eo), ("SARIMA", so), ("LSTM + ETS", (lo_ + eo) / 2))},
    multi={k: float(ape(f)[k1].mean()) for k, f in (("LSTM", lm), ("ETS", em), ("SARIMA", sm), ("LSTM + ETS", (lm + em) / 2))},
    dm_ets_vs_lstm=dm_d(((act - eo) ** 2 - (act - lo_) ** 2)[k1].ravel()),
    dm_comb_vs_lstm=dm_d(((act - (lo_ + eo) / 2) ** 2 - (act - lo_) ** 2)[k1].ravel()),
    dm_comb_vs_ets=dm_d(((act - (lo_ + eo) / 2) ** 2 - (act - eo) ** 2)[k1].ravel()))
out["E_refit_seconds_per_network"] = [float(np.mean([x["time_s"] for r in RJ for x in r["runs"]])),
                                      float(np.min([x["time_s"] for r in RJ for x in r["runs"]])),
                                      float(np.max([x["time_s"] for r in RJ for x in r["runs"]]))]
print("E horizon", {k: np.round(v_, 1).tolist() for k, v_ in out["E_by_horizon"].items()})
print("E without 2020", out["E_without_2020"]); print("E refit s", out["E_refit_seconds_per_network"])

# ---------------- F. monthly forecasts of every model
rows = [dict(evaluation="test period", origin="2020-02-01", date=str(dd)[:10], horizon=1, actual=a_, LSTM=l_,
             SARIMA=s_, ETS=e_, naive=n_, seasonal_naive=sn_)
        for dd, a_, l_, s_, e_, n_, sn_ in zip(tdates, yt, lstm, sar, ets, M["Naive"], M["Seasonal naive"])]
for r, a_, l1, lmu, e1, emu, s1, smu in zip(RJ, act, lo_, lm, eo, em, so, sm):
    oi = FULL.index.get_loc(pd.Timestamp(r["origin"]))
    for h in range(12):
        base = dict(origin=r["origin"], date=r["dates"][h], horizon=h + 1, actual=a_[h])
        rows.append(dict(base, evaluation="rolling origin, one month ahead", LSTM=l1[h], SARIMA=s1[h], ETS=e1[h],
                         naive=FULL.iloc[oi - 1 + h], seasonal_naive=FULL.iloc[oi - 12 + h]))
        rows.append(dict(base, evaluation="rolling origin, 1-12 months ahead", LSTM=lmu[h], SARIMA=smu[h], ETS=emu[h],
                         naive=FULL.iloc[oi - 1], seasonal_naive=FULL.iloc[oi - 12 + h]))
MF = pd.DataFrame(rows)
MF["LSTM + ETS, equal weights"] = (MF.LSTM + MF.ETS) / 2; MF["LSTM + SARIMA, equal weights"] = (MF.LSTM + MF.SARIMA) / 2
MF.insert(4, "unit", "thousand short tons")
MF.to_csv(f"{O}/monthly_forecasts.csv", index=False, float_format="%.3f")
json.dump(out, open(f"{O}/checks.json", "w"), indent=1, default=float)
