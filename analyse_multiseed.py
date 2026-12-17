"""Multi-seed re-evaluation (PROTOCOL r2): each search's best configuration retrained with 5 fresh seeds.
Writes outputs_r2/multiseed/{per_config.csv, by_method.csv, summary.json}."""
import glob, json
import numpy as np, pandas as pd
from coal_forecast.model import rmse, mape

OUT = "outputs_r2/multiseed"
rows, preds = [], {}
for f in sorted(glob.glob(f"{OUT}/*/*.json")):
    j = json.load(open(f)); R = j["runs"]
    v = np.array([r["val_rmse"] for r in R]); tm = np.array([r["test_mape"] for r in R]); tr = np.array([r["test_rmse"] for r in R])
    key = (j["target"], j["seq_len"], j["method"], j["search_seed"])
    ens_v = np.mean([r["pred_val"] for r in R], 0); ens_t = np.mean([r["pred_test"] for r in R], 0)
    yv, yt = np.array(j["val_actual"]), np.array(j["test_actual"])
    preds[key] = dict(ens_test=ens_t.tolist(), test_actual=yt.tolist())
    rows.append(dict(target=j["target"], seq_len=j["seq_len"], method=j["method"], search_seed=j["search_seed"],
                     **{k: j["hp"][k] for k in ("hidden", "layers", "dropout", "lr")},
                     search_val=j["search_val_rmse"], val_mean=v.mean(), val_sd=v.std(ddof=1), val_min=v.min(), val_max=v.max(),
                     test_mape_mean=tm.mean(), test_mape_sd=tm.std(ddof=1), test_rmse_mean=tr.mean(),
                     ens_val_rmse=rmse(yv, ens_v), ens_test_rmse=rmse(yt, ens_t), ens_test_mape=mape(yt, ens_t)))
P = pd.DataFrame(rows); P.to_csv(f"{OUT}/per_config.csv", index=False)
M = P.groupby(["target", "seq_len", "method"]).agg(search_val=("search_val", "mean"), val_mean=("val_mean", "mean"),
        seed_sd=("val_sd", "mean"), test_mape=("test_mape_mean", "mean"), ens_test_mape=("ens_test_mape", "mean")).reset_index()
M.to_csv(f"{OUT}/by_method.csv", index=False)
pd.set_option("display.width", 220)
print(M.round(2).to_string(index=False))
print("\nmethod means over L and search seeds:")
print(P.groupby(["target", "method"])[["search_val", "val_mean", "val_sd", "test_mape_mean", "ens_test_mape"]].mean().round(2))
print("\nselection by mean validation over 5 fresh seeds, per target:")
fin = {}
for t, g in P.groupby("target"):
    b = g.loc[g.val_mean.idxmin()]; fin[t] = b.to_dict(); print(t, b[["seq_len", "method", "search_seed", "hidden", "layers", "dropout", "lr", "search_val", "val_mean", "val_sd", "test_mape_mean", "ens_test_mape"]].to_dict())
print("\nchange vs level: every change config mean val < every level config?",
      P[P.target == "diff"].val_mean.max() < P[P.target == "level"].val_mean.min(),
      "| change range", P[P.target == "diff"].val_mean.agg(["min", "max"]).round(0).tolist(),
      "| level range", P[P.target == "level"].val_mean.agg(["min", "max"]).round(0).tolist())
# how much of the search-time validation advantage was luck: search val vs fresh-seed mean
P["optimism"] = P.val_mean - P.search_val
print("\nsearch val minus fresh-seed mean (positive = search result was lucky):")
print(P.groupby(["target", "method"]).optimism.mean().round(0))
from scipy.stats import spearmanr
d = P[P.target == "diff"]
print("\nspearman fresh-seed mean val vs mean test MAPE (change):", round(spearmanr(d.val_mean, d.test_mape_mean)[0], 2))
json.dump(dict(final=fin), open(f"{OUT}/summary.json", "w"), indent=1, default=float)
