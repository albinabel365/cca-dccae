"""Design check (before any deep model is run): does linear CCA struggle, and is the oracle ceiling high?"""
import numpy as np
from gen import *
from sklearn.cross_decomposition import CCA

def cca_corrs(Xtr, Ytr, Xte, Yte, k=4):
    m = CCA(n_components=k, max_iter=2000).fit(Xtr, Ytr)
    A, B = m.transform(Xte, Yte)
    return np.array([np.corrcoef(A[:, i], B[:, i])[0, 1] for i in range(k)])

for world in ["curved", "linear"]:
    r_lin, r_orc = [], []
    for seed in [1, 2, 3]:
        tr, te = make_world(world, 5000, seed), make_world(world, 20000, seed + 500)
        Xtr, Xte = standardise(tr["X"], te["X"]); Ytr, Yte = standardise(tr["Y"], te["Y"])
        r_lin.append(cca_corrs(Xtr, Ytr, Xte, Yte))
        # oracle: CCA on the clean cores *as features* with a generous polynomial/trig expansion? -> use cores themselves
        r_orc.append(cca_corrs(tr["cx"], tr["cy"], te["cx"], te["cy"], k=2))
        # noise ceiling with the cores plus noise-free relation: cores are deterministic fn of (a,b)
    print(world, "linear CCA test corr (top4):", np.mean(r_lin, 0).round(3), " core-CCA(top3):", np.mean(r_orc, 0).round(3))
