"""Build the Kaggle script for the multi-seed re-evaluation (PROTOCOL r2).

The best configuration of each of the 54 searches (outputs_r2/{level,diff}/runs/*.json) is retrained with 5 fresh
training seeds (100-104) that no search ever used, so the comparison between methods and the final selection no
longer depend on one lucky initialisation. 54 x 5 = 270 trainings, one Kaggle session, 4 single-thread
subprocess workers (same runner and guards as build_kernel.py).

    python kaggle_r2/build_multiseed.py   -> kaggle_r2/kernel_ms/{run_ms.py, kernel-metadata.json}
    QUICK=1 WORKDIR=<dir> python -c "exec(open('kaggle_r2/kernel_ms/run_ms.py').read())"   -> local smoke test
"""
import base64, glob, io, json, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SEEDS = [100, 101, 102, 103, 104]

jobs = []
for f in sorted(glob.glob(str(ROOT / "outputs_r2" / "*" / "runs" / "*.json"))):
    r = json.load(open(f))
    jobs.append(dict(target=r["target"], seq_len=r["seq_len"], method=r["method"], search_seed=r["seed"],
                     hp=r["hp"], search_val_rmse=r["val_rmse"]))
assert len(jobs) == 54, len(jobs)
jobs.sort(key=lambda j: -j["seq_len"])          # longest first

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for f in sorted((ROOT / "coal_forecast").glob("*.py")):
        tf.add(f, arcname=f"coal_forecast/{f.name}")
    tf.add(ROOT / "data/processed/us_coal_production_monthly_full.csv",
           arcname="data/processed/us_coal_production_monthly_full.csv")
    data = json.dumps(dict(jobs=jobs, seeds=SEEDS)).encode()
    ti = tarfile.TarInfo("ms_jobs.json"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
blob = base64.b64encode(buf.getvalue()).decode()

WORKER = r'''"""Retrain one search's best configuration with fresh seeds: python ms_worker.py <job index>"""
import json, os, sys, time
from pathlib import Path

k = int(sys.argv[1])
QUICK = os.environ.get("QUICK") == "1"
WORK = Path(os.environ["R2_WORK"]); T0 = float(os.environ["R2_T0"])
spec = json.load(open(Path(__file__).parent / "ms_jobs.json"))
j, seeds = spec["jobs"][k], spec["seeds"]
os.environ.update(TARGET=j["target"], PROTOCOL="r2", TORCH_THREADS="1")
import numpy as np, torch
from coal_forecast import config as C
if QUICK:
    C.MAX_EPOCHS = 3; seeds = seeds[:2]
from coal_forecast.data import prepare
from coal_forecast.model import train, predict, inv, rmse, mape
torch.set_num_threads(1)
print(f"start job {k}: {j['target']} {j['method']} L={j['seq_len']} s={j['search_seed']} at {time.time() - T0:.0f}s", flush=True)
D = prepare(j["seq_len"], target=j["target"])
yv = D["bval"] + inv(D, D["yval"]); yt = D["bte"] + inv(D, D["yte"])
res = []
for s in seeds:
    t = time.perf_counter()
    m, ep = train(j["hp"], D, s)
    pv = D["bval"] + inv(D, predict(m, D["Xval"])); pt = D["bte"] + inv(D, predict(m, D["Xte"]))
    res.append(dict(train_seed=s, epochs=ep, time_s=time.perf_counter() - t, val_rmse=rmse(yv, pv),
                    test_rmse=rmse(yt, pt), test_mape=mape(yt, pt), pred_val=pv.tolist(), pred_test=pt.tolist()))
    print(f"eval seed={s} val={res[-1]['val_rmse']:.1f} test MAPE={res[-1]['test_mape']:.2f}% epochs={ep}", flush=True)
out = WORK / "outputs_r2" / "multiseed" / j["target"]
out.mkdir(parents=True, exist_ok=True)
(out / f"{j['method'].replace(' ', '_')}_L{j['seq_len']}_s{j['search_seed']}.json").write_text(
    json.dumps(dict(j, runs=res, val_actual=yv.tolist(), test_actual=yt.tolist()), indent=1))
print(f"DONE job {k} mean val={np.mean([r['val_rmse'] for r in res]):.1f}", flush=True)
'''

SCRIPT = r'''"""Multi-seed re-evaluation (PROTOCOL r2): best configuration of each of 54 searches x 5 fresh training seeds."""
import base64, io, json, os, platform, subprocess, sys, tarfile, time
from pathlib import Path


def main():
    QUICK = os.environ.get("QUICK") == "1"
    WORK = Path(os.environ.get("WORKDIR", "/kaggle/working"))
    SRC, LOGS = WORK / "src", WORK / "outputs_r2" / "multiseed" / "logs"
    T0 = time.time()
    SOFT = T0 + (44 * 60 if not QUICK else 60)
    HARD = T0 + (56 * 60 if not QUICK else 120)
    STALL = T0 + (6 * 60 if not QUICK else 30)
    WORKERS = 4 if not QUICK else 2
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_THREADS="1", PROTOCOL="r2",
               R2_WORK=str(WORK), R2_T0=str(T0), PYTHONPATH=str(SRC), PYTHONUNBUFFERED="1")
    SRC.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    if not (SRC / "coal_forecast").exists():
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(SRC)
    (SRC / "ms_worker.py").write_text(WORKER)
    spec = json.load(open(SRC / "ms_jobs.json"))
    jobs = list(range(len(spec["jobs"]))) if not QUICK else [0, 53]
    n_seeds = len(spec["seeds"]) if not QUICK else 2
    todo, running, status = list(jobs), {}, {}
    next_report, speed_checked = T0 + 300, False
    while todo or running:
        now = time.time()
        for j, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close(); del running[j]
                status[j] = "done" if p.returncode == 0 else f"failed (rc={p.returncode})"
                if p.returncode != 0:
                    print(f"FAILED job {j}:\n" + (LOGS / f"job{j}.log").read_text()[-2000:], flush=True)
        if now > HARD:
            print("hard deadline reached: killing unfinished jobs", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (hard deadline)"
            running.clear(); break
        evals = sum((LOGS / f"job{j}.log").read_text().count("\neval ") for j in status.keys() | running.keys()
                    if (LOGS / f"job{j}.log").exists())
        if now > STALL and evals == 0:
            print("ABORT: no training finished in the first minutes; worker logs follow", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (stall)"
                print(f"--- job {j}:\n" + (LOGS / f"job{j}.log").read_text()[-1500:], flush=True)
            running.clear(); break
        if not QUICK and not speed_checked and now > T0 + 8 * 60:
            speed_checked = True
            proj = n_seeds * len(jobs) / max(evals, 1) * (now - T0) / 60
            print(f"[speed check] {evals} trainings in {(now - T0) / 60:.1f} min -> projected {proj:.0f} min", flush=True)
            if proj > 100:
                print("ABORT: far too slow to finish within the time limit", flush=True)
                for j, (p, fh) in running.items():
                    p.kill(); p.wait(); fh.close(); status[j] = "killed (too slow)"
                running.clear(); break
        if sum(v.startswith("failed") for v in status.values()) >= WORKERS and not any(v == "done" for v in status.values()):
            print("ABORT: the first jobs all failed", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (failures)"
            running.clear(); break
        while todo and len(running) < WORKERS and now < SOFT:
            j = todo.pop(0); fh = open(LOGS / f"job{j}.log", "w")
            p = subprocess.Popen([sys.executable, str(SRC / "ms_worker.py"), str(j)], env=env, stdout=fh,
                                 stderr=subprocess.STDOUT, cwd=str(SRC))
            running[j] = (p, fh)
        if now >= SOFT and todo:
            for j in todo:
                status[j] = "skipped (deadline)"
            todo = []
        if now > next_report:
            print(f"[{(now - T0) / 60:.0f} min] done={sum(v == 'done' for v in status.values())} "
                  f"running={len(running)} trainings so far={evals}", flush=True)
            next_report += 300
        time.sleep(2 if not QUICK else 0.5)
    info = dict(python=platform.python_version(), cpus=os.cpu_count(), seeds=spec["seeds"],
                results={str(j): status.get(j, "not started") for j in jobs}, total_wall_s=time.time() - T0)
    (WORK / "outputs_r2" / "multiseed" / "run_info_ms.json").write_text(json.dumps(info, indent=1))
    done = sum(s == "done" for s in status.values())
    print(f"finished: {done}/{len(jobs)} jobs in {info['total_wall_s'] / 60:.1f} min", flush=True)
    with tarfile.open(WORK / "outputs_r2_multiseed.tar.gz", "w:gz") as tf:
        tf.add(WORK / "outputs_r2" / "multiseed", arcname="outputs_r2/multiseed")


BLOB = "__BLOB__"
WORKER = __WORKER__

if __name__ == "__main__":
    main()
'''

out = HERE / "kernel_ms"
out.mkdir(exist_ok=True)
(out / "run_ms.py").write_text(SCRIPT.replace("__WORKER__", repr(WORKER)).replace("__BLOB__", blob))
meta = {"id": "axlsyukron/coal-lstm-hpo-r2-multiseed", "title": "coal-lstm-hpo-r2-multiseed", "code_file": "run_ms.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("kernel written:", out / "run_ms.py", len(jobs), "jobs x", len(SEEDS), "seeds")
