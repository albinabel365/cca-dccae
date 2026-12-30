"""Result figures 06-19 from results/runs.jsonl and the saved test embeddings of world 1 (no training)."""
import safety  # noqa: F401
import json, glob, os
import numpy as np
from style import *
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(0)
rows = [r for line in open("results/runs.jsonl") for r in json.loads(line)["records"]]


def vals(cfg, n, m, key, last=False):
    out = {}
    for r in rows:
        if r["cfg"] == cfg and r["n"] == n and r["method"] == m:
            src = r.get("last", r) if last else r
            v = src
            for k in key.split("."):
                v = v[int(k)] if k.isdigit() else v.get(k)
            out[r["rep"]] = v
    return out


def ci(v):
    v = np.asarray(list(v), float)
    bs = rng.choice(v, (5000, len(v))).mean(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pci(a, b):
    ks = sorted(set(a) & set(b))
    return ci([a[k] - b[k] for k in ks])


NS = (300, 1000, 5000)
MAIN = ["CCA", "KCCA", "DCCA", "DCCAE1"]


def load_emb(n):
    """Saved test embeddings of world 1 (first 3000 test points)."""
    f = f"results/emb_n{n}_rep1.npz"
    out = {}
    if n == 300 or not os.path.exists(f):
        for g in glob.glob(f"results/emb_n{n}_rep1_*.npz"):
            d = np.load(g)
            name = g.split("_rep1_")[1][:-4]
            out[name] = (d["zx"], d["zy"]); s, u = d["s"], d["u"]
        return s, u, out
    d = np.load(f)
    for m in ("CCA", "KCCA", "DCCA", "DCCAE0.1", "DCCAE1", "DCCAE10"):
        out[m] = (d[f"{m}_x"], d[f"{m}_y"])
    return d["s"], d["u"], out


# ---------------------------------------------------------------- 06 what each method "sees" on the sheet
s, u, E = load_emb(5000)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
for ax, m in zip(axes, MAIN):
    z = E[m][0][:, 0]
    ax.scatter(s[:, 0], s[:, 1], c=z, cmap="viridis", s=7)
    ax.set_title(MNAME[m], color=MCOL[m] if m != "CCA" else MUTED)
    ax.set_xlabel("a (along the sheet)"); ax.set_aspect("equal"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
axes[0].set_ylabel("b (across the sheet)")
fig.suptitle("The first shared reading of each method, painted back onto the hidden sheet", y=1.03, fontsize=13, weight="bold")
fig.text(0.5, -0.1, "Linear CCA: repeating stripes - a straight cut through a rolled scroll crosses the sheet several times, so one reading means several places.\nDeep CCA: one smooth slope across the sheet - each reading points to one region.   (world 1, n = 5000, test points)",
         ha="center", color=MUTED, fontsize=10.5)
fig.tight_layout()
save(fig, "06_what_each_method_reads.png")

# ---------------------------------------------------------------- 07 headline: rho-sum vs n
fig, ax = plt.subplots(figsize=(9.5, 5.4))
ax.axhspan(4, 4.15, color=GRID); ax.text(0.02, 4.03, "perfect agreement on all 4 readings = 4", color=MUTED, fontsize=9.5, transform=ax.get_yaxis_transform())
xs = np.arange(3)
for j, m in enumerate(["CCA", "KCCA", "DCCA", "DCCAE1"]):
    c = [ci(vals("main", n, m, "sum_test").values()) for n in NS]
    mu = [x[0] for x in c]; lo = [x[0] - x[1] for x in c]; hi = [x[2] - x[0] for x in c]
    off = (j - 1.5) * 0.06
    ax.errorbar(xs + off, mu, yerr=[lo, hi], marker="o", ms=8, lw=2.4, capsize=4, color=MCOL[m], label=MNAME[m])
    ax.text(xs[-1] + off + 0.1, mu[-1] + {"DCCA": 0.09, "DCCAE1": -0.11}.get(m, 0), f"{mu[-1]:.2f}", va="center", color=MCOL[m], fontsize=10, weight="bold")
ax.set_xticks(xs); ax.set_xticklabels([f"n = {n}\npairs to learn from" for n in NS])
ax.set_ylabel("shared correlation on NEW data\n(sum of 4 canonical correlations)")
ax.set_ylim(-0.1, 4.2); ax.set_xlim(-0.3, 2.45)
ax.legend(loc="center right", frameon=False)
ax.set_title("Straight rulers find nothing; learned bends find almost everything")
fig.text(0.5, -0.03, "Mean over 20 independent worlds, 95% bootstrap intervals (most are smaller than the dots). Test set: 20 000 fresh pairs.",
         ha="center", color=MUTED, fontsize=9.5)
fig.tight_layout()
save(fig, "07_headline_correlation.png")

# ---------------------------------------------------------------- 08 the four readings at n=5000
fig, ax = plt.subplots(figsize=(10, 4.8))
w = 0.2
for j, m in enumerate(MAIN):
    mu = [np.mean(list(vals("main", 5000, m, f"rho_test.{k}").values())) for k in range(4)]
    ax.bar(np.arange(4) + (j - 1.5) * w, mu, w, color=MCOL[m], label=MNAME[m])
    for k, v in enumerate(mu):
        ax.text(k + (j - 1.5) * w, max(v, 0) + 0.02, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(["1st shared reading", "2nd", "3rd", "4th"])
ax.set_ylabel("correlation on new data"); ax.set_ylim(0, 1.1)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax.set_title("Each method's four shared readings (n = 5000)", pad=34)
fig.tight_layout()
save(fig, "08_four_readings.png")

# ---------------------------------------------------------------- 09 the shared space (X side, first two readings)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
col = sheet_colors(s)
for ax, m in zip(axes, MAIN):
    z = E[m][0]
    ax.scatter(z[:, 0], z[:, 1], c=col, s=5, alpha=0.8)
    ax.set_title(MNAME[m], color=MCOL[m] if m != "CCA" else MUTED)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("reading 1"); ax.set_ylabel("reading 2")
fig.suptitle("Inside the shared space: the scroll's points placed by each method's first two readings", y=1.03, fontsize=13, weight="bold")
fig.text(0.5, -0.04, "Colours are the hidden sheet (as in figure 1). An ordered rainbow means the method has unrolled the scroll; a muddle means it has not.",
         ha="center", color=MUTED, fontsize=10.5)
fig.tight_layout()
save(fig, "09_inside_shared_space.png")

# ---------------------------------------------------------------- 10 do the two sides agree? (reading 1, X vs Y)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, m in zip(axes, ("CCA", "DCCAE1")):
    zx, zy = E[m][0][:, 0], E[m][1][:, 0]
    r = np.corrcoef(zx, zy)[0, 1]
    ax.scatter(zx, zy, c=col, s=5, alpha=0.8)
    ax.set_title(f"{MNAME[m]}: correlation {r:.2f}", color=GREEN if r > 0.5 else RUST)
    ax.set_xlabel("reading 1 from the scroll (X)"); ax.set_ylabel("reading 1 from the dial (Y)")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Two witnesses, one story? Each dot is one test pair", y=1.02, fontsize=13, weight="bold")
fig.tight_layout()
save(fig, "10_two_sides_agree.png")

# ---------------------------------------------------------------- 11 sheet recovery vs teacher
fig, ax = plt.subplots(figsize=(10, 5))
w = 0.16
for j, m in enumerate(MAIN + ["Teacher"]):
    c = [ci(vals("main", n, m, "sheet_knn_x").values()) for n in NS]
    mu = [x[0] for x in c]
    ax.bar(np.arange(3) + (j - 2) * w, mu, w, color=MCOL[m], label=MNAME[m],
           yerr=[[x[0] - x[1] for x in c], [x[2] - x[0] for x in c]], capsize=2, ecolor=MUTED,
           hatch="//" if m == "Teacher" else None, edgecolor="white" if m == "Teacher" else None)
    for k, v in enumerate(mu):
        ax.text(k + (j - 2) * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, rotation=90)
ax.set_xticks(range(3)); ax.set_xticklabels([f"n = {n}" for n in NS])
ax.set_ylim(0, 1.12); ax.set_ylabel("how well the hidden sheet (a, b)\ncan be read back from the shared space (R²)")
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
ax.set_title("Deep CCA recovers the hidden cause almost as well as a model that was shown the answers", pad=30, fontsize=12)
fig.text(0.5, -0.03, "R² of a 10-nearest-neighbour probe fitted on training embeddings, scored on test. Teacher = supervised nets trained WITH the true (a, b); a reference only.",
         ha="center", color=MUTED, fontsize=9)
fig.tight_layout()
save(fig, "11_sheet_recovery.png")

# ---------------------------------------------------------------- 12 what is each reading made of? (exploratory, world 1)
def knn_fit_pred(F, z, k=15):
    """2-fold cross-fitted kNN prediction of z from features F (every point predicted by a model that never saw it)."""
    p = np.empty_like(z)
    h = len(z) // 2
    for tr_, te_ in ((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))):
        p[te_] = KNeighborsRegressor(k).fit(F[tr_], z[tr_]).predict(F[te_])
    return p


def r2(z, p):
    return 1 - ((z - p) ** 2).sum() / ((z - z.mean()) ** 2).sum()


methods12 = ["CCA", "DCCA", "DCCAE1", "DCCAE10"]
H = np.zeros((len(methods12) * 4, 3))
for i, m in enumerate(methods12):
    for k in range(4):
        zx, zy = E[m][0][:, k], E[m][1][:, k]
        z = (zx - zx.mean()) / zx.std()
        ps = knn_fit_pred(s, z)
        resid = z - ps
        H[4 * i + k] = [abs(np.corrcoef(zx, zy)[0, 1]), r2(z, ps), r2(resid, knn_fit_pred(u, resid))]
H = H.clip(0, 1)
fig, ax = plt.subplots(figsize=(8.2, 8.6))
ax.imshow(H, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
for (i, j), v in np.ndenumerate(H):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else INK, fontsize=10)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["agrees with the\nother view\n(|correlation|)", "explained by the\nhidden sheet\n(R²)", "of what is left,\nexplained by X's\nprivate junk (R²)"], fontsize=9.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(H))); ax.set_yticklabels([f"{MNAME[m]} · reading {k+1}" for m in methods12 for k in range(4)], fontsize=9.5)
for i in range(1, len(methods12)):
    ax.axhline(4 * i - 0.5, color=BG, lw=4)
ax.set_title("What is each shared reading made of?  (exploratory, world 1, n = 5000, 3000 test points)", fontsize=11, pad=12, y=-0.07)
fig.tight_layout()
save(fig, "12_what_each_reading_is_made_of.png")
json.dump({f"{m}|{k+1}": dict(agree=round(H[4*i+k, 0], 3), sheet=round(H[4*i+k, 1], 3), junk_in_rest=round(H[4*i+k, 2], 3))
           for i, m in enumerate(methods12) for k in range(4)}, open("results/probe_components.json", "w"), indent=1)

# ---------------------------------------------------------------- 13 a walk across the sheet
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4))
for row, (axis_i, fixed_i, lab) in enumerate(((0, 1, "walk ALONG the sheet"),
                                              (1, 0, "walk ACROSS the sheet"))):
    sel = np.where(np.abs(s[:, fixed_i]) < 0.08)[0]
    sel = sel[np.argsort(s[sel, axis_i])]
    for ax, m in zip(axes[row], ("CCA", "DCCAE1")):
        z = E[m][0][sel]
        sc = ax.scatter(z[:, 0], z[:, 1], c=s[sel, axis_i], cmap="viridis", s=18, zorder=2)
        ax.set_title(f"{MNAME[m]}: {lab}", fontsize=11, color=MCOL[m] if m != "CCA" else MUTED)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("reading 1"); ax.set_ylabel("reading 2")
fig.colorbar(sc, ax=axes, shrink=0.6, label="position on the walk (-1 → 1)")
fig.suptitle("Take a walk on the hidden sheet and watch the footprints in the shared space\n(dot colour = how far along the walk; a smooth colour trail = an unrolled map)", fontsize=12.5, weight="bold")
save(fig, "13_walk_across_the_sheet.png")

# ---------------------------------------------------------------- 14 when does the autoencoder help?
fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
ax = axes[0]
for k, n in enumerate(NS):
    c = pci(vals("main", n, "DCCAE1", "sum_test"), vals("main", n, "DCCA", "sum_test"))
    ax.bar(k, c[0], 0.55, color=GREEN if c[1] > 0 else (RUST if c[2] < 0 else SAND))
    ax.errorbar(k, c[0], yerr=[[c[0] - c[1]], [c[2] - c[0]]], color=INK, capsize=6, lw=1.6)
    ax.text(k, c[2] + 0.01, f"{c[0]:+.3f}\n[{c[1]:+.3f}, {c[2]:+.3f}]", ha="center", va="bottom", fontsize=9.5)
ax.axhline(0, color=MUTED, lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels([f"n = {n}" for n in NS])
ax.set_ylabel("DCCAE (λ=1) minus DCCA\nshared correlation on new data")
ax.set_ylim(-0.06, 0.3)
ax.set_title("The redraw rule helps when data are scarce")
ax = axes[1]
lams = ["DCCA", "DCCAE0.1", "DCCAE1", "DCCAE10"]
for j, (last, lab, c_) in enumerate(((False, "with early stopping", BLUE), (True, "no early stopping (fixed 2000 steps)", RUST))):
    mu = [ci(vals("main", 300, m, "sum_test", last=last).values()) for m in lams]
    ax.errorbar(np.arange(4) + (j - 0.5) * 0.12, [x[0] for x in mu], yerr=[[x[0] - x[1] for x in mu], [x[2] - x[0] for x in mu]],
                marker="o", ms=8, lw=2.2, capsize=4, color=c_, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels(["λ = 0\n(DCCA)", "λ = 0.1", "λ = 1", "λ = 10"])
ax.set_xlabel("weight of the redraw (reconstruction) rule")
ax.set_ylabel("shared correlation on new data (n = 300)")
ax.legend(frameon=False, loc="lower right")
ax.set_title("With only 300 pairs, the redraw rule acts as a seatbelt")
fig.tight_layout()
save(fig, "14_when_the_autoencoder_helps.png")

# ---------------------------------------------------------------- 15 the price: private junk leaks in
fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
ax = axes[0]
lamx = [0, 0.1, 1, 10]
for n, c_ in zip(NS, (SAND, AMBER, INK)):
    mu = [ci(vals("main", n, m, "priv_knn_x").values()) for m in lams]
    ax.errorbar(range(4), [x[0] for x in mu], yerr=[[x[0] - x[1] for x in mu], [x[2] - x[0] for x in mu]], marker="o", lw=2.2, capsize=4, color=c_, label=f"n = {n}")
ax.axhline(0, color=MUTED, lw=1, ls=":")
ax.set_xticks(range(4)); ax.set_xticklabels(["λ = 0\n(DCCA)", "λ = 0.1", "λ = 1", "λ = 10"])
ax.set_ylabel("private junk readable from the\nshared space (R², 0 = none)")
ax.set_xlabel("weight of the redraw rule")
ax.legend(frameon=False)
ax.set_title("The redraw rule lets private junk in")
ax = axes[1]
labs = [("0.0", "junk0.0"), ("0.8", "main"), ("2.0", "junk2.0")]
reps10 = range(1, 11)
for m, mk in (("DCCA", "o"), ("DCCAE1", "s"), ("DCCAE10", "D")):
    sh = [np.mean([vals(c, 1000, m, "sheet_knn_x")[r] for r in reps10]) for _, c in labs]
    jk = [np.mean([vals(c, 1000, m, "priv_knn_x")[r] for r in reps10]) for _, c in labs]
    ax.plot(range(3), sh, marker=mk, color=MCOL[m], lw=2.2, label=f"{MNAME[m]}: hidden sheet")
    ax.plot(range(3), jk, marker=mk, color=MCOL[m], lw=2.2, ls="--", label=f"{MNAME[m]}: private junk")
ax.set_xticks(range(3)); ax.set_xticklabels(["no junk", "some junk\n(main setting)", "lots of junk"])
ax.set_ylabel("R² readable from the shared space")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="center left", bbox_to_anchor=(0, 0.55))
ax.set_title("More junk in the data → more leaks (n = 1000)")
fig.tight_layout()
save(fig, "15_junk_leaks_in.png")

# ---------------------------------------------------------------- 16 controls
fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
ax = axes[0]
ms = ["CCA", "KCCA", "DCCA", "DCCAE1"]
trn = [np.mean(list(vals("null", 1000, m, "rho_train.0").values())) for m in ms]
tst = [np.mean(np.abs(list(vals("null", 1000, m, "rho_test.0").values()))) for m in ms]
ax.bar(np.arange(4) - 0.18, trn, 0.36, color=SAND, label="on the shuffled pairs it trained on")
ax.bar(np.arange(4) + 0.18, tst, 0.36, color=INK, label="on genuine new pairs")
for k in range(4):
    ax.text(k - 0.18, trn[k] + 0.02, f"{trn[k]:.2f}", ha="center", fontsize=9.5)
    ax.text(k + 0.18, tst[k] + 0.02, f"{tst[k]:.2f}", ha="center", fontsize=9.5)
ax.set_xticks(range(4)); ax.set_xticklabels([MNAME[m] for m in ms])
ax.set_ylabel("1st shared correlation"); ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Shuffled pairs: the nets memorise, the test stays honest")
ax = axes[1]
ml = ["CCA", "DCCA-linear", "DCCA", "DCCAE1"]
mu = [np.mean(list(vals("linear", 1000, m, "sum_test").values())) for m in ml]
top2 = [np.mean(list(vals("linear", 1000, m, "top2_test").values())) for m in ml]
ax.bar(range(4), top2, 0.55, color=[SAND, "#8E9AAF", BLUE, GREEN], label="readings 1-2")
ax.bar(range(4), np.array(mu) - np.array(top2), 0.55, bottom=top2, color=[SAND, "#8E9AAF", BLUE, GREEN], alpha=0.45, label="readings 3-4")
for k in range(4):
    ax.text(k, mu[k] + 0.05, f"{mu[k]:.2f}", ha="center", fontsize=10)
ax.set_xticks(range(4)); ax.set_xticklabels(["linear CCA", "DCCA with\nlinear nets", "DCCA", "DCCAE λ=1"])
ax.set_ylim(0, 4.4); ax.set_ylabel("shared correlation on new data")
ax.set_title("A straight-line world: nothing is lost, the check matches")
fig.tight_layout()
save(fig, "16_controls.png")

# ---------------------------------------------------------------- 17 results table as an image
cols = ["shared corr.\n(max 4)", "hidden sheet\nrecovered (R²)", "private junk\nin space (R²)", "train−test\ngap"]
tbl_m = ["CCA", "KCCA", "DCCA", "DCCAE1", "DCCAE10"]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, n in zip(axes, NS):
    ax.axis("off")
    cell = []
    for m in tbl_m:
        g = {r: sum(x["rho_train"]) for r, x in {rr["rep"]: rr for rr in rows if rr["cfg"] == "main" and rr["n"] == n and rr["method"] == m}.items()}
        gap = np.mean([g[r] - v for r, v in vals("main", n, m, "sum_test").items()])
        cell.append([f"{np.mean(list(vals('main', n, m, 'sum_test').values())):.2f}",
                     f"{np.mean(list(vals('main', n, m, 'sheet_knn_x').values())):.2f}",
                     f"{np.mean(list(vals('main', n, m, 'priv_knn_x').values())):.2f}", f"{gap:.2f}"])
    t = ax.table(cellText=cell, rowLabels=[MNAME[m] for m in tbl_m], colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.9)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID); c.set_facecolor("#FFFFFF" if i > 0 else "#EFE8D8")
    ax.set_title(f"n = {n} training pairs", fontsize=12)
fig.suptitle("All the numbers (means over 20 worlds, measured on 20 000 new pairs)", fontsize=13, weight="bold", y=1.02)
fig.tight_layout()
save(fig, "17_results_table.png")
