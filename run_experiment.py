"""Run hyperparameter searches and save one JSON per (method, sequence length, seed).

    python run_experiment.py --seq-len 12            # grid, PSO and GA, seeds 0-2 (existing runs are skipped)
    python run_experiment.py --seq-len 12 --quick    # smoke test
"""
import argparse, json, time
import numpy as np
import torch
from coal_forecast import config as C
from coal_forecast.data import prepare
from coal_forecast.model import train, evaluate
from coal_forecast.optimizers import METHODS

ap = argparse.ArgumentParser()
ap.add_argument("--seq-len", type=int, required=True)
ap.add_argument("--methods", nargs="+", default=list(METHODS))
ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
torch.set_num_threads(a.threads)
if a.quick:
    C.MAX_EPOCHS, C.GRID = 5, {k: v[:1] if k != "hidden" else v[:2] for k, v in C.GRID.items()}
    C.PSO.update(particles=2, iterations=2); C.GA.update(population=2, generations=2); a.seeds = [0]

D = prepare(a.seq_len)
outdir = C.OUT / ("runs_quick" if a.quick else "runs"); outdir.mkdir(parents=True, exist_ok=True)
for method in a.methods:
    seeds = a.seeds                                   # grid search uses the same seeds as GA and PSO (first revision)
    for seed in seeds:
        f = outdir / f"{method.replace(' ', '_')}_L{a.seq_len}_s{seed}.json"
        if f.exists():
            print("skip", f.name); continue
        t0 = time.perf_counter()
        ev = METHODS[method](D, seed)
        search_time = time.perf_counter() - t0
        val_rmse, hp = ev.best
        m, ep = train(hp, D, seed)                    # same seed -> same model as in the search
        r = evaluate(m, D)
        res = dict(method=method, seq_len=a.seq_len, seed=seed, hp=hp, val_rmse=val_rmse,
                   search_time_s=search_time, evaluations=len(ev.history), unique_trainings=len(ev.cache),
                   total_epochs=int(sum(e for _, e in ev.cache.values())),
                   final_epochs=ep,
                   train=dict(rmse=r["tr"]["rmse"], mape=r["tr"]["mape"]),
                   test=dict(rmse=r["te"]["rmse"], mape=r["te"]["mape"]),
                   history=ev.history)
        f.write_text(json.dumps(res, indent=1))
        torch.save(m.state_dict(), f.with_suffix(".pt"))
        print(f"{method:12s} L={a.seq_len} seed={seed} {hp} val={val_rmse:.1f} "
              f"test MAPE={r['te']['mape']:.2f}% time={search_time:.0f}s unique={len(ev.cache)}", flush=True)
