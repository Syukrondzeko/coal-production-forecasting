"""One search in the widened space (second revision): python worker_search.py <L> <method> <seed>

Change target, PROTOCOL r2, SPACE_VARIANT wide (lr up to 0.1, budget 48), ACCOUNTING trained: the search runs until
48 distinct models are trained; the first 48 proposals give the equal-proposal view of the same run.
The best configuration of each view is retrained with the search seed (test evaluation as in the paper) and with
5 fresh seeds 100-104 (multi-seed validation, test predictions, 12-month forecast without refit).
"""
import json, os, sys, time
from pathlib import Path

L, method, seed = int(sys.argv[1]), sys.argv[2].replace("_", " "), int(sys.argv[3])
QUICK = os.environ.get("QUICK") == "1"
WORK = Path(os.environ["R3_WORK"]); T0 = float(os.environ["R3_T0"])
os.environ.update(TARGET="diff", PROTOCOL="r2", SPACE_VARIANT="wide", ACCOUNTING="trained", TORCH_THREADS="1")
import numpy as np
import torch
from coal_forecast import config as C
FRESH = [100, 101, 102, 103, 104]
if QUICK:
    C.MAX_EPOCHS, C.BUDGET, FRESH = 2, 4, [100]
    C.GRID = dict(hidden=[16, 40], layers=[1], dropout=[0.2], log_lr=[-4.0, -1.0])
    C.PSO.update(particles=2); C.GA.update(population=2)
from coal_forecast.data import prepare
from coal_forecast.model import train, evaluate, predict, inv, rmse, mape, forecast
from coal_forecast import optimizers as O
torch.set_num_threads(1)
print(f"start {method} L={L} s={seed} threads={torch.get_num_threads()} at {time.time() - T0:.0f}s", flush=True)

_call = O.Evaluator.__call__
def _logged(self, pos):
    f = _call(self, pos); h = self.history[-1]
    print(f"eval {len(self.history)} val={f:.1f} new={h['new']} epochs={h['epochs']} elapsed={h['elapsed']:.1f}s", flush=True)
    return f
O.Evaluator.__call__ = _logged

D = prepare(L, target="diff")
yv = D["bval"] + inv(D, D["yval"]); yt = D["bte"] + inv(D, D["yte"])
start = time.time() - T0
t0 = time.perf_counter()
ev = O.METHODS[method](D, seed)
search_time = time.perf_counter() - t0
H, B = ev.history, C.BUDGET
HP = ("hidden", "layers", "dropout", "lr")


def view(hist):
    i = int(np.argmin([h["val_rmse"] for h in hist]))       # first minimum = Evaluator.best
    new = [h for h in hist if h["new"]]
    return dict(hp={k: hist[i][k] for k in HP}, val_rmse=hist[i]["val_rmse"], best_at=i + 1,
                time_to_best_s=hist[i]["elapsed"], proposals=len(hist), trained=len(new),
                epochs=int(sum(h["epochs"] for h in new)), time_s=hist[-1]["elapsed"])


views = dict(proposals=view(H[:B]), trained=view(H))
configs = {}
for v in views.values():
    key = json.dumps(v["hp"], sort_keys=True)
    v["key"] = key
    if key in configs:
        continue
    m, ep = train(v["hp"], D, seed)                           # same seed -> same model as in the search
    r = evaluate(m, D)
    c = dict(hp=v["hp"], search_seed_model=dict(epochs=ep, train_mape=r["tr"]["mape"], test_rmse=r["te"]["rmse"],
                                                 test_mape=r["te"]["mape"], pred_test=r["te"]["yhat"].tolist()),
             fresh=[])
    for s in FRESH:
        t = time.perf_counter()
        m, ep = train(v["hp"], D, s)
        pv = D["bval"] + inv(D, predict(m, D["Xval"])); pt = D["bte"] + inv(D, predict(m, D["Xte"]))
        f12 = forecast(m, D, L, C.HORIZON)                    # weights from the Jan 2020 fit, history to Apr 2025
        c["fresh"].append(dict(train_seed=s, epochs=ep, time_s=time.perf_counter() - t, val_rmse=rmse(yv, pv),
                               test_rmse=rmse(yt, pt), test_mape=mape(yt, pt), pred_val=pv.tolist(),
                               pred_test=pt.tolist(), forecast12_no_refit=f12.tolist()))
        print(f"fresh seed={s} val={c['fresh'][-1]['val_rmse']:.1f} test MAPE={c['fresh'][-1]['test_mape']:.2f}%", flush=True)
    configs[key] = c

res = dict(method=method, seq_len=L, seed=seed, target="diff", protocol="r2", space="wide", budget=B,
           search_time_s=search_time, wall_start_s=start, wall_end_s=time.time() - T0, views=views,
           configs=configs, history=H, val_actual=yv.tolist(), test_actual=yt.tolist(),
           test_dates=[str(d)[:10] for d in D["dates_te"]])
out = WORK / "outputs_r3" / "diff" / "runs"
out.mkdir(parents=True, exist_ok=True)
(out / f"{method.replace(' ', '_')}_L{L}_s{seed}.json").write_text(json.dumps(res))
p = views["proposals"]; t = views["trained"]
print(f"DONE {method} L={L} s={seed} val(prop)={p['val_rmse']:.1f} val(trained)={t['val_rmse']:.1f} "
      f"proposals={t['proposals']} trained={t['trained']} time={search_time:.0f}s", flush=True)
