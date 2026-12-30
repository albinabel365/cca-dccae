"""Regression check: the optimised code must reproduce numbers already stored by the old code (same job, same seeds)."""
import safety  # noqa: F401
import json, time
import run_main as R
from core import evaluate

key = "main|n1000|rep1"
old = {}
for line in open(R.OUT):
    for r in json.loads(line)["records"]:
        if r["key"] == key:
            old[R.method_name(r)] = r
job = [j for j in R.jobs() if j["key"] == key][0]
tr, va, te = R.load_data(job)
for name in ("CCA", "KCCA"):
    t = time.time()
    m = R.make(name, job["rep"]).fit(tr, va)
    r = evaluate(m, tr, te)
    print(f"{name:5s} old rho-sum {old[name]['sum_test']:.6f}  new {r['sum_test']:.6f}  | old sheet R2 {old[name]['sheet_knn_x']:.6f} "
          f"new {r['sheet_knn_x']:.6f}  ({time.time()-t:.1f}s, old run took {old[name]['secs']:.0f}s under contention)")
