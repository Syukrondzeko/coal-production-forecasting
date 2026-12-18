"""Analysis of the widened-space runs (outputs_r3/): optimizer comparison under both budget views, multi-seed
selection, test-period benchmarks and Diebold-Mariano tests, rolling-origin evaluation, 12-month forecasts.
Writes outputs_r3/{searches.csv, by_method.csv, rolling_by_model.csv, summary_r3.json}.
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats

O = "outputs_r3"
FULL = pd.read_csv("data/processed/us_coal_production_monthly_full.csv", parse_dates=["Date"]).set_index("Date").Production
# SARIMA/ETS chosen and fitted on Jan 1973 - Jan 2020; SARIMA with the orders of differencing fixed before AIC
# selection (sarima_differencing.py) when that file exists, otherwise the original selection over D in {0, 1}
SBF = "outputs/stat_benchmarks_sarima_fixed_d.json"
SB = json.load(open(SBF if os.path.exists(SBF) else "outputs/stat_benchmarks.json"))
ORDER = ["Grid search", "Random search", "GA", "PSO"]


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
def mape(a, b): a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.abs((a - b) / a)) * 100)


def dm(e1, e2, h=1):
    """Diebold-Mariano on squared errors with the Harvey-Leybourne-Newbold correction; negative = model 1 better"""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; n = len(d)
    gam = [np.mean((d[k:] - d.mean()) * (d[:n - k] - d.mean())) for k in range(h)]
    s = d.mean() / np.sqrt((gam[0] + 2 * sum(gam[1:])) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))


runs = [json.load(open(f)) for f in sorted(glob.glob(f"{O}/diff/runs/*.json"))]
assert len(runs) == 36, len(runs)
yv = np.array(runs[0]["val_actual"]); yt = np.array(runs[0]["test_actual"]); tdates = pd.to_datetime(runs[0]["test_dates"])
rows = []
for r in runs:
    for view in ("proposals", "trained"):
        v = r["views"][view]; c = r["configs"][v["key"]]; F = c["fresh"]
        ens_t = np.mean([f["pred_test"] for f in F], 0)
        rows.append(dict(method=r["method"], seq_len=r["seq_len"], seed=r["seed"], view=view, **v["hp"],
                         lr_at_upper=v["hp"]["lr"] >= 0.0999, search_val=v["val_rmse"], best_at=v["best_at"],
                         proposals=v["proposals"], trained=v["trained"], epochs=v["epochs"], time_s=v["time_s"],
                         time_to_best_s=v["time_to_best_s"],
                         test_mape_search_seed=c["search_seed_model"]["test_mape"],
                         test_rmse_search_seed=c["search_seed_model"]["test_rmse"],
                         ms_val_mean=np.mean([f["val_rmse"] for f in F]), ms_val_sd=np.std([f["val_rmse"] for f in F], ddof=1),
                         ms_test_mape_mean=np.mean([f["test_mape"] for f in F]), ms_test_mape_sd=np.std([f["test_mape"] for f in F], ddof=1),
                         ms_test_rmse_mean=np.mean([f["test_rmse"] for f in F]),
                         ens_test_mape=mape(yt, ens_t), ens_test_rmse=rmse(yt, ens_t), key=v["key"]))
S = pd.DataFrame(rows)
S.drop(columns="key").to_csv(f"{O}/searches.csv", index=False)
P = S[S.view == "proposals"]; T = S[S.view == "trained"]

agg = lambda d: d.groupby(["seq_len", "method"]).agg(
    search_val=("search_val", "mean"), ms_val=("ms_val_mean", "mean"), test_mape=("test_mape_search_seed", "mean"),
    test_mape_sd=("test_mape_search_seed", "std"), test_mape_min=("test_mape_search_seed", "min"),
    test_mape_max=("test_mape_search_seed", "max"), ms_test_mape=("ms_test_mape_mean", "mean"),
    proposals=("proposals", "mean"), trained=("trained", "mean"), epochs=("epochs", "mean"), time_s=("time_s", "mean"),
    time_sd=("time_s", "std"), lr_at_upper=("lr_at_upper", "sum")).reset_index()
BM = pd.concat([agg(P).assign(view="proposals"), agg(T).assign(view="trained")])
BM.to_csv(f"{O}/by_method.csv", index=False)

# ---- method comparisons over the 9 (L, seed) pairs, equal-proposal view ----
def paired(col, view_df):
    W = view_df.pivot_table(index=["seq_len", "seed"], columns="method", values=col)
    out = {}
    for a in ORDER:
        for b in ORDER:
            if a < b:
                d = W[a] - W[b]
                out[f"{a} vs {b}"] = dict(mean_diff=float(d.mean()), a_better=int((d < 0).sum()),
                                          p=float(stats.wilcoxon(W[a], W[b]).pvalue) if (d != 0).any() else 1.0)
    return out

overall = lambda d: d.groupby("method").agg(search_val=("search_val", "mean"), ms_val=("ms_val_mean", "mean"),
                                            test_mape=("test_mape_search_seed", "mean"), ms_test_mape=("ms_test_mape_mean", "mean"),
                                            trained=("trained", "mean"), proposals=("proposals", "mean"),
                                            epochs=("epochs", "mean"), time_s=("time_s", "mean"),
                                            lr_at_upper=("lr_at_upper", "sum")).round(3)
best_search = P.loc[P.groupby(["seq_len"]).search_val.idxmin(), ["seq_len", "method", "seed", "search_val"]]
best_search_all = P.loc[P.search_val.idxmin()]
best_ms_all = P.loc[P.ms_val_mean.idxmin()]
sp_single = stats.spearmanr(P.search_val, P.test_mape_search_seed)
sp_ms = stats.spearmanr(P.ms_val_mean, P.ms_test_mape_mean)

# ---- selected model: lowest 5-seed mean validation RMSE (equal-proposal view) ----
sel = best_ms_all
rsel = next(r for r in runs if r["method"] == sel.method and r["seq_len"] == sel.seq_len and r["seed"] == sel.seed)
csel = rsel["configs"][sel.key]; F = csel["fresh"]
lstm_seeds = np.array([f["pred_test"] for f in F]); lstm = lstm_seeds.mean(0)
v = FULL.reindex(pd.date_range("1973-01-01", "2025-04-01", freq="MS")).to_numpy(float)
nte = len(yt); naive = v[-nte - 1:-1]; snaive = v[-nte - 12:-12]
ets = np.array(SB["ETS"]["test_pred"]); sar = np.array(SB["SARIMA"]["test_pred"])
assert np.allclose(v[-nte:], yt)
M = {"LSTM (5-seed average)": lstm, "ETS": ets, "SARIMA": sar, "Naive": naive, "Seasonal naive": snaive,
     "LSTM + ETS, equal weights": (lstm + ets) / 2, "LSTM + SARIMA, equal weights": (lstm + sar) / 2}
for i, f in enumerate(F):
    M[f"LSTM seed {f['train_seed']}"] = lstm_seeds[i]
test_tab = {k: dict(rmse=rmse(yt, p), mape=mape(yt, p)) for k, p in M.items()}
E = {k: yt - p for k, p in M.items()}
pairs = [("LSTM (5-seed average)", b) for b in ("Naive", "Seasonal naive", "SARIMA", "ETS")] + [
    ("LSTM + ETS, equal weights", "LSTM (5-seed average)"), ("LSTM + ETS, equal weights", "ETS"),
    ("LSTM + SARIMA, equal weights", "LSTM (5-seed average)"), ("ETS", "SARIMA")]
test_dm = [dict(a=a, b=b, stat=dm(E[a], E[b])[0], p=dm(E[a], E[b])[1]) for a, b in pairs]
seed_dm_ets = [dm(yt - lstm_seeds[i], yt - ets) for i in range(len(F))]
seed_dm_comb = [dm(yt - (lstm_seeds[i] + ets) / 2, yt - lstm_seeds[i]) for i in range(len(F))]

# ---- 12-month forecast without refit (weights from the Jan 2020 fit) ----
fd = pd.date_range("2025-05-01", periods=12, freq="MS"); a12 = FULL.reindex(fd).to_numpy(float)
nr = np.array([f["forecast12_no_refit"] for f in F])

# ---- rolling origin ----
STF = f"{O}/roll/stat_rolling_sarima_fixed_d.json"
stat = json.load(open(STF if os.path.exists(STF) else f"{O}/roll/stat_rolling.json"))
ST = {s["origin"]: s for s in stat}
roll = [json.load(open(f)) for f in sorted(glob.glob(f"{O}/roll/L*.json"))]
rrows, series = [], {}
for r in roll:
    o = r["origin"]; a = np.array(r["actual"]); s = ST[o]
    oi = FULL.index.get_loc(pd.Timestamp(o))
    base = dict(actual=a, naive_one=FULL.iloc[oi - 1:oi + 11].to_numpy(float), naive_multi=np.full(12, FULL.iloc[oi - 1]),
                snaive=FULL.iloc[oi - 12:oi].to_numpy(float))
    one = np.array([x["one_step"] for x in r["runs"]]); mul = np.array([x["multi"] for x in r["runs"]])
    series.setdefault(r["tag"], {})[o] = dict(base, lstm_one=one.mean(0), lstm_multi=mul.mean(0),
                                              lstm_one_seeds=one, lstm_multi_seeds=mul,
                                              ets_one=np.array(s["ETS"]["one_step"]), ets_multi=np.array(s["ETS"]["multi"]),
                                              sar_one=np.array(s["SARIMA"]["one_step"]), sar_multi=np.array(s["SARIMA"]["multi"]))
    assert np.allclose(a, s["actual"])
roll_res = {}
for tag, d in series.items():
    org = sorted(d); cat = lambda k: np.concatenate([d[o][k] for o in org])
    a = cat("actual")
    one = {"LSTM": cat("lstm_one"), "ETS": cat("ets_one"), "SARIMA": cat("sar_one"), "Naive": cat("naive_one"),
           "Seasonal naive": cat("snaive")}
    one["LSTM + ETS"] = (one["LSTM"] + one["ETS"]) / 2; one["LSTM + SARIMA"] = (one["LSTM"] + one["SARIMA"]) / 2
    mul = {"LSTM": cat("lstm_multi"), "ETS": cat("ets_multi"), "SARIMA": cat("sar_multi"), "Naive": cat("naive_multi"),
           "Seasonal naive": cat("snaive")}
    mul["LSTM + ETS"] = (mul["LSTM"] + mul["ETS"]) / 2; mul["LSTM + SARIMA"] = (mul["LSTM"] + mul["SARIMA"]) / 2
    per_origin = {o: {k: mape(d[o]["actual"], d[o][f"{m}_multi"] if m != "snaive" else d[o]["snaive"])
                      for k, m in (("LSTM", "lstm"), ("ETS", "ets"), ("SARIMA", "sar"), ("Seasonal naive", "snaive"))}
                  for o in org}
    seed_one = [mape(a, np.concatenate([d[o]["lstm_one_seeds"][i] for o in org])) for i in range(5)]
    seed_mul = [mape(a, np.concatenate([d[o]["lstm_multi_seeds"][i] for o in org])) for i in range(5)]
    dmo = {f"{x} vs {y}": dm(a - one[x], a - one[y]) for x, y in
           (("LSTM + ETS", "LSTM"), ("ETS", "LSTM"), ("ETS", "SARIMA"), ("LSTM", "Naive"), ("LSTM", "Seasonal naive"),
            ("LSTM + ETS", "ETS"), ("LSTM + SARIMA", "LSTM"), ("SARIMA", "LSTM"))}
    first = next(x for x in roll if x["tag"] == tag)
    roll_res[tag] = dict(seq_len=first["seq_len"], hp=first["hp"], methods=first["methods"], mean_val=first["mean_val"],
                         origins=org, n=len(a),
                         one_step={k: dict(mape=mape(a, p), rmse=rmse(a, p)) for k, p in one.items()},
                         multi={k: dict(mape=mape(a, p), rmse=rmse(a, p)) for k, p in mul.items()},
                         lstm_seed_mape_one=seed_one, lstm_seed_mape_multi=seed_mul,
                         dm_one_step={k: dict(stat=s_, p=p_) for k, (s_, p_) in dmo.items()},
                         per_origin_multi_mape=per_origin)
RR = pd.DataFrame([dict(tag=t, seq_len=v_["seq_len"], methods="+".join(v_["methods"]), mean_val=v_["mean_val"],
                        **{f"one_{k}": v_["one_step"][k]["mape"] for k in v_["one_step"]},
                        **{f"multi_{k}": v_["multi"][k]["mape"] for k in v_["multi"]}) for t, v_ in roll_res.items()])
RR.to_csv(f"{O}/rolling_by_model.csv", index=False)
sel_tag = next(t for t, v_ in roll_res.items() if v_["seq_len"] == sel.seq_len and sel.method in v_["methods"])
refit12 = series[sel_tag]["2025-05-01"]

out = dict(
    n_searches=len(runs),
    overall_proposals=overall(P).to_dict(orient="index"), overall_trained=overall(T).to_dict(orient="index"),
    paired_ms_val=paired("ms_val_mean", P), paired_search_val=paired("search_val", P),
    paired_ms_test=paired("ms_test_mape_mean", P),
    best_search_val_by_L=best_search.to_dict(orient="records"),
    best_search_val_overall=best_search_all[["method", "seq_len", "seed", "search_val", "test_mape_search_seed"]].to_dict(),
    lr_upper_count=int(P.lr_at_upper.sum()), lr_ge_001=int((P.lr >= 0.0099).sum()),
    lr_values=P.lr.describe().to_dict(),
    spearman_single=dict(rho=sp_single.statistic, p=sp_single.pvalue), spearman_multiseed=dict(rho=sp_ms.statistic, p=sp_ms.pvalue),
    test_mape_range_search_seed=[float(P.test_mape_search_seed.min()), float(P.test_mape_search_seed.max())],
    selected=dict(method=sel.method, seq_len=int(sel.seq_len), seed=int(sel.seed), hp={k: sel[k] for k in ("hidden", "layers", "dropout", "lr")},
                  ms_val_mean=sel.ms_val_mean, ms_val_sd=sel.ms_val_sd, search_val=sel.search_val,
                  test_mape_seeds=[f["test_mape"] for f in F], test_rmse_seeds=[f["test_rmse"] for f in F],
                  train_epochs=[f["epochs"] for f in F]),
    test=test_tab, test_dm=test_dm, seed_dm_vs_ets=seed_dm_ets, seed_dm_comb_vs_lstm=seed_dm_comb,
    forecast12=dict(no_refit_seed_mape=[mape(a12, x) for x in nr], no_refit_avg_mape=mape(a12, nr.mean(0)),
                    no_refit_avg_rmse=rmse(a12, nr.mean(0)),
                    refit_seed_mape=[mape(a12, x) for x in refit12["lstm_multi_seeds"]], refit_avg_mape=mape(a12, refit12["lstm_multi"]),
                    refit_avg_rmse=rmse(a12, refit12["lstm_multi"]),
                    ets_mape=mape(a12, refit12["ets_multi"]), sarima_mape=mape(a12, refit12["sar_multi"]),
                    snaive_mape=mape(a12, refit12["snaive"]), naive_mape=mape(a12, refit12["naive_multi"]),
                    comb_ets_mape=mape(a12, (refit12["lstm_multi"] + refit12["ets_multi"]) / 2),
                    comb_sar_mape=mape(a12, (refit12["lstm_multi"] + refit12["sar_multi"]) / 2),
                    refit_values=refit12["lstm_multi"].tolist(), no_refit_values=nr.mean(0).tolist(), actual=a12.tolist()),
    rolling_selected_tag=sel_tag, rolling=roll_res,
    stat_rolling_specs=[dict(origin=s["origin"], sarima=[s["SARIMA"]["order"], s["SARIMA"]["seasonal_order"]], ets=s["ETS"]["spec"]) for s in stat])
json.dump(out, open(f"{O}/summary_r3.json", "w"), indent=1, default=float)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(BM.round(2).to_string(index=False))
print("\nOVERALL proposals\n", overall(P)); print("\nOVERALL trained\n", overall(T))
print("\npaired ms_val", json.dumps(out["paired_ms_val"], indent=0)); print("paired search_val", json.dumps(out["paired_search_val"], indent=0))
print("paired ms_test", json.dumps(out["paired_ms_test"], indent=0))
print("\nbest search val by L\n", best_search); print("lr at 0.1:", out["lr_upper_count"], "of 36; lr>=0.01:", out["lr_ge_001"])
print("spearman single", out["spearman_single"], "multiseed", out["spearman_multiseed"])
print("\nSELECTED", json.dumps(out["selected"], default=float))
print(pd.DataFrame(test_tab).T.round(2)); print(pd.DataFrame(test_dm).round(4))
print("seed DM vs ETS", np.round(seed_dm_ets, 3).tolist()); print("seed DM comb vs lstm", np.round(seed_dm_comb, 3).tolist())
print("\n12-month", json.dumps({k: v_ for k, v_ in out["forecast12"].items() if "values" not in k and k != "actual"}, default=float))
print("\nROLLING\n", RR.round(2).to_string(index=False)); print("selected tag", sel_tag)
print(json.dumps(roll_res[sel_tag]["dm_one_step"], indent=0)); print(json.dumps(roll_res[sel_tag]["per_origin_multi_mape"], indent=0))
print("seed one/multi", np.round(roll_res[sel_tag]["lstm_seed_mape_one"], 2), np.round(roll_res[sel_tag]["lstm_seed_mape_multi"], 2))
print(out["stat_rolling_specs"])
