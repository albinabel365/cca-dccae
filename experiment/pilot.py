"""Pilot on EXCLUDED replicate 101 (never used in the main run): checks that every method trains and sets nothing but plumbing."""
import time, sys, numpy as np
from gen import *
from core import *

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rep = 101
tr, va, te = [make_world("curved", N, 1000 * rep + j) for N, j in ((n, 1), (n, 2), (20000, 3))]
Xtr, Xva, Xte = standardise(tr["X"], va["X"], te["X"])
Ytr, Yva, Yte = standardise(tr["Y"], va["Y"], te["Y"])
for d, x, y in ((tr, Xtr, Ytr), (va, Xva, Yva), (te, Xte, Yte)):
    d["X"], d["Y"] = x, y
for mdl in [LinearCCA(), RFFCCA(), DeepCCA(0.0), DeepCCA(1.0), Teacher()]:
    t = time.time()
    mdl.fit(tr, va)
    r = evaluate(mdl, tr, te)
    print(f"{mdl.name:16s} n={n} {time.time()-t:5.1f}s rho_te={np.round(r['rho_test'],3)} top2_tr={r['top2_train']:.2f} "
          f"sheet_knn_x={r['sheet_knn_x']:.2f} lin={r['sheet_lin_x']:.2f} priv_knn_x={r['priv_knn_x']:.2f}", getattr(mdl, 'best_step', ''))
