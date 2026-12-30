"""Scores every pre-registered prediction in PROTOCOL.md and writes results/summary.json + results/summary.md."""
import json, numpy as np

rows = []
for line in open("results/runs.jsonl"):
    for r in json.loads(line)["records"]:
        rows.append(r)
print(len(rows), "records")
rng = np.random.default_rng(0)


def get(cfg, n, method, key, last=False, reps=None):
    out = {}
    for r in rows:
        if r["cfg"] == cfg and r["n"] == n and r["method"] == method and (reps is None or r["rep"] in reps):
            src = r["last"] if last and "last" in r else r
            v = src
            for k in key.split("."):
                v = v[int(k)] if k.isdigit() else v.get(k) if isinstance(v, dict) else None
                if v is None: break
            if v is not None: out[r["rep"]] = v
    return out


def ci(v, B=10000):
    v = np.asarray(list(v), float)
    if len(v) == 0: return (np.nan, np.nan, np.nan)
    bs = rng.choice(v, (B, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pdiff(a, b):
    ks = sorted(set(a) & set(b))
    return ci([a[k] - b[k] for k in ks])


def fmt(t, d=3): return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


S, md = {}, []
methods = ["CCA", "KCCA", "DCCA", "DCCAE0.1", "DCCAE1", "DCCAE10", "Teacher"]
metrics = [("sum_test", "ρ-sum"), ("rho_test.0", "ρ1"), ("sheet_knn_x", "sheet kNN R²"), ("sheet_lin_x", "sheet lin R²"),
           ("priv_knn_x", "junk kNN R²")]
for n in (300, 1000, 5000):
    md.append(f"\n### Main grid, n = {n} (20 worlds, mean [95% CI])\n")
    md.append("| method | " + " | ".join(m[1] for m in metrics) + " | train ρ-sum − test | fixed-budget ρ-sum |")
    md.append("|---|" + "---|" * (len(metrics) + 2))
    for m in methods:
        cells = []
        for k, lab in metrics:
            v = get("main", n, m, k)
            c = ci(v.values()) if v else (np.nan,) * 3
            S[f"main|{n}|{m}|{k}"] = c
            cells.append(fmt(c))
        tr = get("main", n, m, "rho_train.0")
        if m not in ("Teacher",):
            gap = pdiff({r: sum(x["rho_train"]) for r, x in {rr["rep"]: rr for rr in rows if rr["cfg"] == "main" and rr["n"] == n and rr["method"] == m}.items()},
                        get("main", n, m, "sum_test"))
            lastv = get("main", n, m, "sum_test", last=True) if m.startswith("DCCA") else {}
            lc = ci(lastv.values()) if lastv else None
        else:
            gap, lc = None, None
        md.append(f"| {m} | " + " | ".join(cells) + f" | {fmt(gap) if gap else '-'} | {fmt(lc) if lc else '-'} |")
        if gap: S[f"main|{n}|{m}|gap"] = gap
        if lc: S[f"main|{n}|{m}|last_sum"] = lc

H = {}
# H1
h1 = all(S[f"main|{n}|CCA|sum_test"][0] < 0.25 and S[f"main|{n}|CCA|rho_test.0"][0] < 0.2 for n in (300, 1000, 5000))
H["H1"] = (h1, {n: (round(S[f"main|{n}|CCA|sum_test"][0], 3), round(S[f"main|{n}|CCA|rho_test.0"][0], 3)) for n in (300, 1000, 5000)})
# H2
v = {m: S[f"main|5000|{m}|sheet_knn_x"][0] for m in ("DCCA", "DCCAE1")}
H["H2"] = (all(x >= 0.85 for x in v.values()), {k: round(x, 3) for k, x in v.items()})
# H3
g300 = pdiff(get("main", 300, "DCCAE1", "sum_test"), get("main", 300, "DCCA", "sum_test"))
g5000 = pdiff(get("main", 5000, "DCCAE1", "sum_test"), get("main", 5000, "DCCA", "sum_test"))
g1000 = pdiff(get("main", 1000, "DCCAE1", "sum_test"), get("main", 1000, "DCCA", "sum_test"))
H["H3"] = (g300[0] > 0.05 and g300[1] > 0 and abs(g5000[0]) < 0.05, dict(n300=fmt(g300), n1000=fmt(g1000), n5000=fmt(g5000)))
# H4
d10 = pdiff(get("main", 1000, "DCCAE10", "priv_knn_x"), get("main", 1000, "DCCA", "priv_knn_x"))
pm = [S[f"main|1000|{m}|priv_knn_x"][0] for m in ("DCCA", "DCCAE0.1", "DCCAE1", "DCCAE10")]
H["H4"] = (d10[0] > 0.05 and all(pm[i] <= pm[i + 1] for i in range(3)), dict(gap_lam10=fmt(d10), means=[round(x, 3) for x in pm]))
# H5
k300 = pdiff(get("main", 300, "KCCA", "sum_test"), get("main", 300, "DCCA", "sum_test"))
k5000 = pdiff(get("main", 5000, "DCCA", "sum_test"), get("main", 5000, "KCCA", "sum_test"))
k1000 = pdiff(get("main", 1000, "DCCA", "sum_test"), get("main", 1000, "KCCA", "sum_test"))
H["H5"] = (k300[0] > 0 and k5000[0] > 0, dict(KCCA_minus_DCCA_n300=fmt(k300), DCCA_minus_KCCA_n1000=fmt(k1000), DCCA_minus_KCCA_n5000=fmt(k5000)))
# H6, H9
lin = {m: ci(get("linear", 1000, m, "sum_test").values()) for m in ("CCA", "DCCA-linear", "DCCA", "DCCAE1")}
d6 = {m: pdiff(get("linear", 1000, m, "sum_test"), get("linear", 1000, "CCA", "sum_test")) for m in ("DCCA", "DCCAE1", "DCCA-linear")}
H["H6"] = (all(d6[m][0] >= -0.05 for m in ("DCCA", "DCCAE1")), {m: fmt(d6[m]) for m in d6} | {"CCA_abs": fmt(lin["CCA"])})
H["H9"] = (abs(d6["DCCA-linear"][0]) < 0.02, fmt(d6["DCCA-linear"]))
# H7
h7 = {}
for m in ("CCA", "KCCA", "DCCA", "DCCAE1"):
    te = get("null", 1000, m, "rho_test.0"); trn = get("null", 1000, m, "rho_train.0")
    h7[m] = (round(float(np.mean(np.abs(list(te.values())))), 3), round(float(np.mean(list(trn.values()))), 3))
H["H7"] = (all(h7[m][0] < 0.1 for m in h7) and all(h7[m][1] > 0.5 for m in ("DCCA", "DCCAE1")), {m: f"test|ρ1|={a}, train ρ1={b}" for m, (a, b) in h7.items()})
# H8
reps10 = set(range(1, 11))
gaps = {}
for label, cfg, n in (("0.0", "junk0.0", 1000), ("0.8", "main", 1000), ("2.0", "junk2.0", 1000)):
    gaps[label] = pdiff(get(cfg, n, "DCCAE1", "sheet_knn_x", reps=reps10), get(cfg, n, "DCCA", "sheet_knn_x", reps=reps10))
H["H8"] = (gaps["0.0"][0] > gaps["0.8"][0] > gaps["2.0"][0], {k: fmt(v) for k, v in gaps.items()})
S["H"] = {k: [bool(v[0]), v[1]] for k, v in H.items()}

md.append("\n### Junk sweep, n = 1000, 10 worlds (sheet kNN R² and junk kNN R²)\n")
md.append("| junk strength | method | ρ-sum | sheet kNN R² | junk kNN R² |\n|---|---|---|---|---|")
for label, cfg in (("0.0", "junk0.0"), ("0.8", "main"), ("2.0", "junk2.0")):
    for m in ("CCA", "KCCA", "DCCA", "DCCAE1", "DCCAE10"):
        c = [ci(get(cfg, 1000, m, k, reps=reps10).values()) for k in ("sum_test", "sheet_knn_x", "priv_knn_x")]
        for k, x in zip(("sum", "sheet", "priv"), c): S[f"junk|{label}|{m}|{k}"] = x
        md.append(f"| {label} | {m} | " + " | ".join(fmt(x) for x in c) + " |")
md.append("\n### Linear world, n = 1000, 10 worlds\n\n| method | ρ-sum |\n|---|---|")
for m in lin: md.append(f"| {m} | {fmt(lin[m])} |")
md.append("\n### Null (shuffled pairs), n = 1000, 10 worlds: mean |test ρ1| and mean train ρ1\n\n| method | test | train |\n|---|---|---|")
for m, (a, b) in h7.items(): md.append(f"| {m} | {a} | {b} |")
md.append("\n## Pre-registered predictions\n")
for k, (ok, d) in H.items():
    md.append(f"- **{k}: {'HELD' if ok else 'DID NOT HOLD'}** {d}")

open("results/summary.md", "w", encoding="utf-8").write("\n".join(md))
json.dump(S, open("results/summary.json", "w"), indent=1, default=float)
print("\n".join(md))
