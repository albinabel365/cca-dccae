"""Main run (see PROTOCOL.md), laptop-safe version.

- ONE process, every maths library capped at 1 thread, below-normal priority (see safety.py).
- Every finished method is appended to results/runs.jsonl at once, so a crash loses at most one model.
- Resumable at the method level: finished (job, method) pairs are skipped.
- Each record carries wall time, CPU seconds and peak memory, so the run can be calibrated.

Usage:
  python run_main.py                       # everything that is left
  python run_main.py --only "main|n1000|rep14"   # one job (calibration / test)
  python run_main.py --max-jobs 3          # stop after 3 jobs
"""
import safety  # noqa: F401  must be first
import argparse, json, os, time
import numpy as np

RES = "results"
os.makedirs(RES, exist_ok=True)
OUT = f"{RES}/runs.jsonl"
TEACHER_REPS = set(range(1, 6))       # the label-trained teacher is a reference line only: 5 worlds are enough


def jobs():
    J = []
    for n in (5000, 1000, 300):
        for rep in range(1, 21):
            m = ["CCA", "KCCA", "DCCA", "DCCAE0.1", "DCCAE1", "DCCAE10"] + (["Teacher"] if rep in TEACHER_REPS else [])
            J.append(dict(cfg="main", world="curved", n=n, priv=0.8, rep=rep, null=False, methods=m))
    for priv in (0.0, 2.0):
        for rep in range(1, 11):
            J.append(dict(cfg=f"junk{priv}", world="curved", n=1000, priv=priv, rep=rep, null=False,
                          methods=["CCA", "KCCA", "DCCA", "DCCAE1", "DCCAE10"]))
    for rep in range(1, 11):
        J.append(dict(cfg="linear", world="linear", n=1000, priv=0.8, rep=rep, null=False,
                      methods=["CCA", "DCCA-linear", "DCCA", "DCCAE1"]))
        J.append(dict(cfg="null", world="curved", n=1000, priv=0.8, rep=rep, null=True,
                      methods=["CCA", "KCCA", "DCCA", "DCCAE1"]))
    for j in J:
        j["key"] = f"{j['cfg']}|n{j['n']}|rep{j['rep']}"
    return J


def make(name, rep):
    from core import LinearCCA, RFFCCA, DeepCCA, Teacher
    if name == "CCA": return LinearCCA()
    if name == "KCCA": return RFFCCA(seed=rep)
    if name == "Teacher": return Teacher(seed=rep)
    if name == "DCCA-linear": return DeepCCA(0.0, seed=rep, linear=True)
    if name == "DCCA": return DeepCCA(0.0, seed=rep)
    return DeepCCA(float(name.replace("DCCAE", "")), seed=rep)


def method_name(r):
    """Old records store the display name (e.g. 'DCCAE(lam=1)'); map everything to the job's method id."""
    return r.get("method_id", r["method"])


def finished():
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            for r in json.loads(line)["records"]:
                done.add((r["key"], method_name(r)))
    return done


def load_data(job):
    from gen import make_world, standardise
    rep, n = job["rep"], job["n"]
    tr, va, te = [make_world(job["world"], N, 1000 * rep + j, priv=job["priv"]) for N, j in ((n, 1), (n, 2), (20000, 3))]
    for key in ("X", "Y"):
        tr[key], va[key], te[key] = standardise(tr[key], va[key], te[key])
    if job["null"]:   # destroy the pairing in train and validation only
        rng = np.random.default_rng(rep)
        tr["Y"] = tr["Y"][rng.permutation(n)]
        va["Y"] = va["Y"][rng.permutation(n)]
    return tr, va, te


def run_method(job, name, tr, va, te):
    from core import evaluate
    probes = not job["null"]
    c0, w0 = safety.usage()[0], time.time()
    m = make(name, job["rep"]).fit(tr, va)
    r = evaluate(m, tr, te, with_probes=probes)
    if job["cfg"] == "main" and job["rep"] == 1 and name != "Teacher":
        Zx, Zy = m.embed(te)        # best-validation checkpoint, saved for the probing figures
        np.savez_compressed(f"{RES}/emb_n{job['n']}_rep1_{name}.npz", s=te["s"][:3000], u=te["u"][:3000], v=te["v"][:3000],
                            zx=Zx[:3000], zy=Zy[:3000])
    if hasattr(m, "curve"):
        r["best_step"], r["val_curve"] = m.best_step, m.curve
        m.use_last(tr)              # fixed-budget variant: correlations only (probes are not used for it)
        r["last"] = evaluate(m, tr, te, with_probes=False)
    cpu, rss, peak = safety.usage()
    wall = time.time() - w0
    r.update(method=name, method_id=name, key=job["key"], cfg=job["cfg"], n=job["n"], rep=job["rep"], priv=job["priv"],
             secs=wall, cpu_secs=cpu - c0, rss_mb=rss, peak_mb=peak)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-jobs", type=int, default=None)
    a = ap.parse_args()
    safety.lower_priority()
    done = finished()
    todo = [j for j in jobs() if any((j["key"], m) not in done for m in j["methods"])]
    if a.only:
        todo = [j for j in todo if j["key"] == a.only]
    if a.max_jobs:
        todo = todo[:a.max_jobs]
    left = sum(sum((j["key"], m) not in done for m in j["methods"]) for j in todo)
    print(f"{len(todo)} jobs / {left} models to run (1 process, 1 thread, below-normal priority)", flush=True)
    t0 = time.time()
    for i, job in enumerate(todo, 1):
        tr, va, te = load_data(job)
        for name in job["methods"]:
            if (job["key"], name) in done:
                continue
            r = run_method(job, name, tr, va, te)
            with open(OUT, "a") as f:
                f.write(json.dumps(dict(key=job["key"], records=[r])) + "\n")
            print(f"  {job['key']:20s} {name:12s} wall {r['secs']:6.1f}s  cpu {r['cpu_secs']:6.1f}s  "
                  f"peak {r['peak_mb']:5.0f} MB  rho-sum {r['sum_test']:.3f}", flush=True)
        print(f"[{i}/{len(todo)}] {job['key']} done, elapsed {(time.time()-t0)/60:.1f} min", flush=True)
