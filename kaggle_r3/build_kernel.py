"""Build the Kaggle scripts for the second revision: widened learning-rate range (0.0001-0.1), budget 48,
random search added, both budget accountings, multi-seed rescoring, rolling-origin evaluation.

    python kaggle_r3/build_kernel.py   -> kaggle_r3/kernel_L{12,24,36}/{run_r3.py, kernel-metadata.json}
    QUICK=1 WORKDIR=<dir> SEQ_LEN=12 python kaggle_r3/kernel_L12/run_r3.py   -> local smoke test

One Kaggle session per input length L. Phase 1: 12 searches (4 methods x 3 seeds), each in its own single-thread
subprocess, 4 at a time (L=12 also runs the rolling-origin SARIMA/ETS job first). Phase 2: for each method, the
configuration with the lowest 5-seed mean validation RMSE (equal-proposal view) is evaluated at 6 yearly origins
(May 2020 - May 2025) with 5 seeds. Guards: probe; stall abort at 6 min; no new search after 40 min; no new
rolling job after 52 min; everything killed at 57 min.
"""
import base64, io, json, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ORIGINS = [f"{y}-05-01" for y in range(2020, 2026)]

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for f in sorted((ROOT / "coal_forecast").glob("*.py")):
        tf.add(f, arcname=f"coal_forecast/{f.name}")
    for w in ("worker_search.py", "worker_roll.py", "worker_stat.py"):
        tf.add(HERE / w, arcname=w)
    tf.add(ROOT / "data/processed/us_coal_production_monthly_full.csv",
           arcname="data/processed/us_coal_production_monthly_full.csv")
blob = base64.b64encode(buf.getvalue()).decode()

SCRIPT = r'''"""Second-revision runs, input length L=__L__ (see kaggle_r3/build_kernel.py in the repository)."""
import base64, glob, io, json, os, platform, subprocess, sys, tarfile, time
from pathlib import Path

ORIGINS = __ORIGINS__
METHODS = ["Grid_search", "Random_search", "PSO", "GA"]


def runner(jobs, cmd, logname, LOGS, env, SRC, WORKERS, soft, hard, stall, T0, QUICK, label):
    todo, running, status = list(jobs), {}, {}
    next_report = time.time() + 300
    while todo or running:
        now = time.time()
        for j, (p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close(); del running[j]
                status[j] = "done" if p.returncode == 0 else f"failed (rc={p.returncode})"
                if p.returncode != 0:
                    print(f"FAILED {logname(j)}:\n" + (LOGS / f"{logname(j)}.log").read_text()[-2000:], flush=True)
        if now > hard:
            print(f"[{label}] hard deadline reached: killing unfinished jobs", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (hard deadline)"
            running.clear(); break
        evals = sum((LOGS / f"{logname(j)}.log").read_text().count("\neval ") for j in status.keys() | running.keys()
                    if (LOGS / f"{logname(j)}.log").exists())
        if stall and now > stall and evals == 0:
            print(f"[{label}] ABORT: nothing finished in the first minutes; logs follow", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (stall)"
                print(f"--- {logname(j)}:\n" + (LOGS / f"{logname(j)}.log").read_text()[-1500:], flush=True)
            running.clear(); break
        if sum(v.startswith("failed") for v in status.values()) >= WORKERS and not any(v == "done" for v in status.values()):
            print(f"[{label}] ABORT: the first jobs all failed", flush=True)
            for j, (p, fh) in running.items():
                p.kill(); p.wait(); fh.close(); status[j] = "killed (failures)"
            running.clear(); break
        while todo and len(running) < WORKERS and now < soft:
            j = todo.pop(0); fh = open(LOGS / f"{logname(j)}.log", "w")
            running[j] = (subprocess.Popen(cmd(j), env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(SRC)), fh)
        if now >= soft and todo:
            for j in todo:
                status[j] = "skipped (deadline)"
            todo = []
        if now > next_report:
            print(f"[{label} {(now - T0) / 60:.0f} min] done={sum(v == 'done' for v in status.values())} "
                  f"running={len(running)} evaluations so far={evals}", flush=True)
            next_report += 300
        time.sleep(2 if not QUICK else 0.5)
    for j in jobs:
        f = LOGS / f"{logname(j)}.log"
        tail = [l for l in f.read_text().splitlines() if l.startswith("DONE")] if f.exists() else []
        print(f"{logname(j)}: {status.get(j, 'not started')} {tail[-1] if tail else ''}", flush=True)
    return status


def main():
    QUICK = os.environ.get("QUICK") == "1"
    L = int(os.environ.get("SEQ_LEN", "__L__"))
    WORK = Path(os.environ.get("WORKDIR", "/kaggle/working"))
    SRC, OUT = WORK / "src", WORK / "outputs_r3"
    LOGS = OUT / "logs"
    T0 = time.time()
    m = 1 if not QUICK else 0.05
    SOFT1, SOFT2, HARD, STALL = T0 + 40 * 60 * m, T0 + 52 * 60 * m, T0 + 57 * 60 * m, T0 + 6 * 60 * m
    WORKERS = 4 if not QUICK else 2
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_THREADS="1",
               R3_WORK=str(WORK), R3_T0=str(T0), PYTHONPATH=str(SRC), PYTHONUNBUFFERED="1")
    SRC.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    if not (SRC / "coal_forecast").exists():
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(SRC)
    (OUT / "origins.json").write_text(json.dumps(ORIGINS))

    probe = ("import os,time,torch; os.environ['TARGET']='diff'; from coal_forecast import config as C;"
             "C.MAX_EPOCHS=5; C.PATIENCE=100; from coal_forecast.data import prepare;"
             "from coal_forecast.model import train; torch.set_num_threads(1); D=prepare(36,target='diff');"
             "t=time.perf_counter(); train(dict(hidden=64,layers=2,dropout=0.2,lr=1e-1),D,0);"
             "print(f'probe: 5 epochs (hidden 64, 2 layers, L=36, lr 0.1) in {time.perf_counter()-t:.1f}s, threads',"
             "torch.get_num_threads(), 'torch', torch.__version__)")
    pr = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=300, cwd=str(SRC))
    print((pr.stdout + pr.stderr[-1500:]).strip(), flush=True)
    if pr.returncode != 0:
        print("ABORT: probe failed", flush=True); return

    # ---- phase 1: searches (+ rolling SARIMA/ETS in the L=12 session) ----
    jobs = [("search", m_, s) for s in (0, 1, 2) for m_ in METHODS]
    if QUICK:
        jobs = jobs[:4]
    if L == 12:
        jobs = [("stat", None, None)] + jobs
    name = lambda j: "stat_rolling" if j[0] == "stat" else f"{j[1]}_L{L}_s{j[2]}"
    cmd = lambda j: ([sys.executable, str(SRC / "worker_stat.py")] if j[0] == "stat" else
                     [sys.executable, str(SRC / "worker_search.py"), str(L), j[1], str(j[2])])
    st1 = runner(jobs, cmd, name, LOGS, env, SRC, WORKERS, SOFT1, HARD, STALL, T0, QUICK, "searches")

    # ---- phase 2: rolling origin for each method's selected configuration (5-seed mean validation) ----
    best = {}
    for f in glob.glob(str(OUT / "diff" / "runs" / f"*_L{L}_s*.json")):
        r = json.load(open(f)); v = r["views"]["proposals"]; c = r["configs"][v["key"]]
        mv = sum(x["val_rmse"] for x in c["fresh"]) / len(c["fresh"])
        if r["method"] not in best or mv < best[r["method"]][0]:
            best[r["method"]] = (mv, v["hp"], r["seed"])
    uniq = {}
    for meth, (mv, hp, s) in sorted(best.items(), key=lambda kv: kv[1][0]):
        key = json.dumps(hp, sort_keys=True)
        uniq.setdefault(key, dict(hp=hp, methods=[], mean_val=mv))["methods"].append(meth)
    rj = []
    for i, (key, u) in enumerate(uniq.items()):
        tag = f"L{L}_c{i}_" + "+".join(x.replace(" ", "") for x in u["methods"])
        for org in (ORIGINS if not QUICK else ORIGINS[-1:]):
            rj.append(dict(tag=tag, seq_len=L, hp=u["hp"], methods=u["methods"], mean_val=u["mean_val"],
                           origin=org, seeds=[100, 101, 102, 103, 104]))
    rj.sort(key=lambda j: j["origin"], reverse=True)   # longest fits first
    (OUT / "roll_jobs.json").write_text(json.dumps(rj, indent=1))
    print(f"rolling origin: {len(uniq)} configurations x {len(ORIGINS)} origins = {len(rj)} jobs", flush=True)
    st2 = runner(list(range(len(rj))), lambda k: [sys.executable, str(SRC / "worker_roll.py"), str(k)],
                 lambda k: f"roll{k}", LOGS, env, SRC, WORKERS, SOFT2, HARD, None, T0, QUICK, "rolling")

    info = dict(seq_len=L, python=platform.python_version(), cpus=os.cpu_count(), probe=pr.stdout.strip(),
                phase1={name(j): st1.get(j, "not started") for j in jobs},
                phase2={rj[k]["tag"] + "_" + rj[k]["origin"]: st2.get(k, "not started") for k in range(len(rj))},
                total_wall_s=time.time() - T0)
    (OUT / f"run_info_L{L}.json").write_text(json.dumps(info, indent=1))
    print(f"finished: phase 1 {sum(v == 'done' for v in st1.values())}/{len(jobs)}, phase 2 "
          f"{sum(v == 'done' for v in st2.values())}/{len(rj)} in {info['total_wall_s'] / 60:.1f} min", flush=True)
    with tarfile.open(WORK / f"outputs_r3_L{L}.tar.gz", "w:gz") as tf:
        tf.add(OUT, arcname="outputs_r3")


BLOB = "__BLOB__"

if __name__ == "__main__":
    main()
'''

for L in (12, 24, 36):
    out = HERE / f"kernel_L{L}"
    out.mkdir(exist_ok=True)
    code = SCRIPT.replace("__L__", str(L)).replace("__ORIGINS__", repr(ORIGINS)).replace("__BLOB__", blob)
    (out / "run_r3.py").write_text(code)
    meta = {"id": f"axlsyukron/coal-lstm-hpo-r3-l{L}", "title": f"coal-lstm-hpo-r3-l{L}", "code_file": "run_r3.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": False, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("kernel written:", out / "run_r3.py")
