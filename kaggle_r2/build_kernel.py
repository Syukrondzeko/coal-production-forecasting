"""Build the Kaggle scripts for the revised-protocol rerun (PROTOCOL r2): 2 targets x 3 L x 3 methods x 3 seeds = 54.

    python kaggle_r2/build_kernel.py   -> kaggle_r2/kernel_L{12,24,36}/{run_r2.py, kernel-metadata.json}
    QUICK=1 WORKDIR=<dir> python -c "exec(open('kaggle_r2/kernel_L12/run_r2.py').read())"   -> local smoke test

One Kaggle session per input length L, run in parallel. Inside a session the 18 searches of that L (both
targets, all methods and seeds, interleaved) run 4 at a time, each as its own single-thread Python process
(subprocess, no multiprocessing), so tuning times are comparable between methods. Every worker writes a log
with one line per evaluation. Guards: a speed probe at start; abort at 6 min if no evaluation has finished;
abort at 8 min if projected time > 100 min; no new search after 44 min; everything killed at 56 min. All worker logs are copied into the session log.
"""
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for f in sorted((ROOT / "coal_forecast").glob("*.py")):
        tf.add(f, arcname=f"coal_forecast/{f.name}")
    tf.add(ROOT / "data/processed/us_coal_production_monthly_full.csv",
           arcname="data/processed/us_coal_production_monthly_full.csv")
blob = base64.b64encode(buf.getvalue()).decode()

WORKER = r'''"""One hyperparameter search (PROTOCOL r2): python r2_worker.py <target> <L> <method> <seed>"""
import json, os, sys, time
from pathlib import Path

target, L, method, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3].replace("_", " "), int(sys.argv[4])
QUICK = os.environ.get("QUICK") == "1"
WORK = Path(os.environ["R2_WORK"]); T0 = float(os.environ["R2_T0"])
os.environ.update(TARGET=target, PROTOCOL="r2", TORCH_THREADS="1")
import torch
from coal_forecast import config as C
if QUICK:
    C.MAX_EPOCHS = 3
    C.GRID = {k: v[:1] if k != "hidden" else v[:2] for k, v in C.GRID.items()}
    C.PSO.update(particles=2, iterations=2); C.GA.update(population=2, generations=2)
from coal_forecast.data import prepare
from coal_forecast.model import train, evaluate
from coal_forecast import optimizers as O
torch.set_num_threads(1)
print(f"start {target} {method} L={L} s={seed} threads={torch.get_num_threads()} at {time.time() - T0:.0f}s", flush=True)

_call = O.Evaluator.__call__
def _logged(self, pos):
    f = _call(self, pos); h = self.history[-1]
    print(f"eval {len(self.history)} val={f:.1f} epochs={h['epochs']} elapsed={h['elapsed']:.1f}s", flush=True)
    return f
O.Evaluator.__call__ = _logged

out = WORK / "outputs_r2" / target / "runs"
out.mkdir(parents=True, exist_ok=True)
D = prepare(L, target=target)
start = time.time() - T0
t0 = time.perf_counter()
ev = O.METHODS[method](D, seed)
search_time = time.perf_counter() - t0
val_rmse, hp = ev.best
m, ep = train(hp, D, seed)
r = evaluate(m, D)
res = dict(method=method, seq_len=L, seed=seed, target=target, protocol="r2", hp=hp, val_rmse=val_rmse,
           search_time_s=search_time, evaluations=len(ev.history), unique_trainings=len(ev.cache),
           total_epochs=int(sum(e for _, e in ev.cache.values())), final_epochs=ep,
           wall_start_s=start, wall_end_s=time.time() - T0,
           train=dict(rmse=r["tr"]["rmse"], mape=r["tr"]["mape"]),
           test=dict(rmse=r["te"]["rmse"], mape=r["te"]["mape"]), history=ev.history)
f = out / f"{method.replace(' ', '_')}_L{L}_s{seed}.json"
f.write_text(json.dumps(res, indent=1))
torch.save(m.state_dict(), f.with_suffix(".pt"))
print(f"DONE {target} {method} L={L} s={seed} val={val_rmse:.1f} test MAPE={r['te']['mape']:.2f}% "
      f"time={search_time:.0f}s trained={len(ev.cache)} epochs={res['total_epochs']}", flush=True)
'''

SCRIPT = r'''"""Revised-protocol rerun (PROTOCOL r2), input length L=__L__: 2 targets x 3 methods x 3 seeds = 18 searches."""
import base64, io, json, os, platform, subprocess, sys, tarfile, time
from pathlib import Path


def main():
    QUICK = os.environ.get("QUICK") == "1"
    L = int(os.environ.get("SEQ_LEN", "__L__"))
    WORK = Path(os.environ.get("WORKDIR", "/kaggle/working"))
    SRC, LOGS = WORK / "src", WORK / "outputs_r2" / "logs"
    T0 = time.time()
    SOFT = T0 + (44 * 60 if not QUICK else 60)    # no new search starts after 44 min
    HARD = T0 + (56 * 60 if not QUICK else 120)   # everything still running is killed at 56 min
    STALL = T0 + (6 * 60 if not QUICK else 30)    # abort if no evaluation has finished by 6 min
    WORKERS = 4 if not QUICK else 2
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_THREADS="1", PROTOCOL="r2",
               R2_WORK=str(WORK), R2_T0=str(T0), PYTHONPATH=str(SRC), PYTHONUNBUFFERED="1")
    SRC.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    if not (SRC / "coal_forecast").exists():
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(SRC)
    (SRC / "r2_worker.py").write_text(WORKER)

    # speed probe: one full training (largest net, 36-month input, change target) in a single-thread subprocess
    probe = ("import os,time,torch; os.environ['TARGET']='diff'; from coal_forecast import config as C;"
             "C.MAX_EPOCHS=5; C.PATIENCE=100; from coal_forecast.data import prepare;"
             "from coal_forecast.model import train; torch.set_num_threads(1); D=prepare(36,target='diff');"
             "t=time.perf_counter(); train(dict(hidden=64,layers=2,dropout=0.2,lr=1e-3),D,0);"
             "print(f'probe: 5 epochs (hidden 64, 2 layers, L=36) in {time.perf_counter()-t:.1f}s, threads',"
             "torch.get_num_threads(), 'torch', torch.__version__)")
    pr = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=300)
    print((pr.stdout + pr.stderr[-1500:]).strip(), flush=True)
    if pr.returncode != 0:
        print("ABORT: probe failed", flush=True); return

    jobs = [(t, L, m, s) for s in (0, 1, 2) for t in ("diff", "level") for m in ("Grid_search", "PSO", "GA")]
    if QUICK:
        jobs = jobs[:4]
    name = lambda j: f"{j[0]}_{j[2]}_L{j[1]}_s{j[3]}"
    todo, running, status = list(jobs), {}, {}
    next_report, speed_checked = T0 + 300, False
    while todo or running:
        now = time.time()
        for j, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close(); del running[j]
                status[j] = "done" if p.returncode == 0 else f"failed (rc={p.returncode})"
                if p.returncode != 0:
                    print(f"FAILED {name(j)}:\n" + (LOGS / f"{name(j)}.log").read_text()[-2000:], flush=True)
        if now > HARD:
            print("hard deadline reached: killing unfinished searches", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (hard deadline)"
            running.clear(); break
        evals = sum((LOGS / f"{name(j)}.log").read_text().count("\neval ") for j in status.keys() | running.keys()
                    if (LOGS / f"{name(j)}.log").exists())
        if now > STALL and evals == 0:
            print("ABORT: no evaluation finished in the first minutes; worker logs follow", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (stall)"
                print(f"--- {name(j)}:\n" + (LOGS / f"{name(j)}.log").read_text()[-1500:], flush=True)
            running.clear(); break
        if not QUICK and not speed_checked and now > T0 + 8 * 60:
            speed_checked = True
            need = 36 * len(jobs)                       # evaluations in the whole session
            proj = need / max(evals, 1) * (now - T0) / 60
            print(f"[speed check] {evals} evaluations in {(now - T0) / 60:.1f} min -> projected {proj:.0f} min "
                  f"for all {len(jobs)} searches", flush=True)
            if proj > 2 * 50:
                print("ABORT: far too slow to finish within the time limit", flush=True)
                for j, (p, fh) in running.items():
                    p.kill(); p.wait(); fh.close(); status[j] = "killed (too slow)"
                running.clear(); break
        if sum(v.startswith("failed") for v in status.values()) >= WORKERS and not any(v == "done" for v in status.values()):
            print("ABORT: the first searches all failed", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (failures)"
            running.clear(); break
        while todo and len(running) < WORKERS and now < SOFT:
            j = todo.pop(0); fh = open(LOGS / f"{name(j)}.log", "w")
            p = subprocess.Popen([sys.executable, str(SRC / "r2_worker.py"), j[0], str(j[1]), j[2], str(j[3])],
                                 env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(SRC))
            running[j] = (p, fh)
        if now >= SOFT and todo:
            for j in todo:
                status[j] = "skipped (deadline)"
            todo = []
        if now > next_report:
            print(f"[{(now - T0) / 60:.0f} min] done={sum(v == 'done' for v in status.values())} "
                  f"running={len(running)} evaluations so far={evals}", flush=True)
            next_report += 300
        time.sleep(2 if not QUICK else 0.5)

    for j in jobs:
        f = LOGS / f"{name(j)}.log"
        tail = [l for l in f.read_text().splitlines() if l.startswith("DONE")] if f.exists() else []
        print(f"{name(j)}: {status.get(j, 'not started')} {tail[-1] if tail else ''}", flush=True)
    info = dict(seq_len=L, python=platform.python_version(), cpus=os.cpu_count(), probe=pr.stdout.strip(),
                results=[dict(target=j[0], seq_len=j[1], method=j[2].replace("_", " "), seed=j[3],
                              status=status.get(j, "not started")) for j in jobs],
                total_wall_s=time.time() - T0)
    try:
        info["lscpu"] = subprocess.run(["lscpu"], capture_output=True, text=True).stdout[:1500]
    except Exception:
        pass
    (WORK / "outputs_r2" / f"run_info_L{L}.json").write_text(json.dumps(info, indent=1))
    done = sum(s == "done" for s in status.values())
    print(f"finished: {done}/{len(jobs)} searches in {info['total_wall_s'] / 60:.1f} min", flush=True)
    with tarfile.open(WORK / f"outputs_r2_L{L}.tar.gz", "w:gz") as tf:
        tf.add(WORK / "outputs_r2", arcname="outputs_r2")


BLOB = "__BLOB__"
WORKER = __WORKER__

if __name__ == "__main__":
    main()
'''

for L in (12, 24, 36):
    out = HERE / f"kernel_L{L}"
    out.mkdir(exist_ok=True)
    code = SCRIPT.replace("__WORKER__", repr(WORKER)).replace("__L__", str(L)).replace("__BLOB__", blob)
    (out / "run_r2.py").write_text(code)
    meta = {"id": f"axlsyukron/coal-lstm-hpo-r2-l{L}", "title": f"coal-lstm-hpo-r2-l{L}", "code_file": "run_r2.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": False, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("kernel written:", out / "run_r2.py")
