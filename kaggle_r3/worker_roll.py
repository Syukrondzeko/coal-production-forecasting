"""Rolling-origin evaluation of one configuration at one origin: python worker_roll.py <job index>

The configuration is retrained (PROTOCOL r2: last 10% of the months before the origin = early-stopping
validation, scaler fitted on the months before them) on all data before the origin, with 5 fresh seeds.
It then forecasts the 12 months from the origin (a) one step ahead from the observed history with fixed weights
and (b) recursively 1-12 months ahead from the origin.
"""
import json, os, sys, time
from pathlib import Path

k = int(sys.argv[1])
QUICK = os.environ.get("QUICK") == "1"
WORK = Path(os.environ["R3_WORK"]); T0 = float(os.environ["R3_T0"])
job = json.load(open(WORK / "outputs_r3" / "roll_jobs.json"))[k]
os.environ.update(TARGET="diff", PROTOCOL="r2", TORCH_THREADS="1")
import numpy as np
import pandas as pd
import torch
from coal_forecast import config as C
C.TEST_FRAC = 0.0
seeds = job["seeds"]
if QUICK:
    C.MAX_EPOCHS, seeds = 2, seeds[:1]
from coal_forecast.data import load_series, prepare
from coal_forecast.model import train, predict, inv, forecast
torch.set_num_threads(1)
print(f"start roll job {k}: {job['tag']} L={job['seq_len']} origin={job['origin']} at {time.time() - T0:.0f}s", flush=True)
L, hp = job["seq_len"], job["hp"]
full = load_series(end="2026-04-01")
v = full.Production.to_numpy(float)
o = int(np.where(full.Date == pd.Timestamp(job["origin"]))[0][0])
D = prepare(L, df=full.iloc[:o].reset_index(drop=True), target="diff")
z = np.concatenate([[np.nan], D["scaler"].transform(np.diff(v)[:, None]).ravel()])
tt = np.arange(o, o + 12)
X = np.stack([z[t - L:t] for t in tt])[..., None].astype("float32")
runs = []
for s in seeds:
    t0 = time.perf_counter()
    m, ep = train(hp, D, s)
    one = v[tt - 1] + inv(D, predict(m, X))
    multi = forecast(m, D, L, 12)
    runs.append(dict(train_seed=s, epochs=ep, time_s=time.perf_counter() - t0, one_step=one.tolist(), multi=multi.tolist()))
    print(f"eval seed={s} epochs={ep}", flush=True)
res = dict(job, actual=v[tt].tolist(), dates=[str(d)[:10] for d in full.Date.iloc[tt]], n_fit_months=o, runs=runs)
out = WORK / "outputs_r3" / "roll"
out.mkdir(parents=True, exist_ok=True)
(out / f"{job['tag']}_{job['origin'][:7]}.json").write_text(json.dumps(res))
print(f"DONE roll job {k}", flush=True)
