"""05: what linear CCA does, in a world where the link is straight vs our curved world (same code, same sample size)."""
import safety  # noqa: F401
import numpy as np
from style import *
from gen import make_world, standardise
from core import fit_cca, canon_corrs

fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
for row, (world, label) in enumerate((("linear", "A straight-line world"), ("curved", "Our world: scroll + dial"))):
    tr = make_world(world, 3000, 1000 * 7 + 1)
    X, Y = standardise(tr["X"])[0], standardise(tr["Y"])[0]
    mx, my, Wx, Wy, rho = fit_cca(X, Y, 2)
    zx, zy = (X - mx) @ Wx, (Y - my) @ Wy
    col = sheet_colors(tr["s"])
    # left: X cloud seen through its first two principal axes, with the CCA ruler direction
    for k, (Z, W, name) in enumerate(((X, Wx, "predictors X (12 numbers)"), (Y, Wy, "targets Y (8 numbers)"))):
        ax = axes[row, k]
        U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        P = Z @ Vt[:2].T
        ax.scatter(P[:, 0], P[:, 1], c=col, s=5, alpha=0.7)
        d = Vt[:2] @ W[:, 0]
        d = d / (np.linalg.norm(d) + 1e-12) * np.abs(P).max() * 0.9
        ax.annotate("", xy=(d[0], d[1]), xytext=(-d[0], -d[1]),
                    arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=2.2))
        ax.set_title(f"{name}\nthe best straight ruler", fontsize=11.5)
        ax.set_xticks([]); ax.set_yticks([])
        if k == 0:
            ax.set_ylabel(label, fontsize=13, weight="bold", color=INK)
    ax = axes[row, 2]
    r = canon_corrs(zx[:, :1], zy[:, :1])[0]
    ax.scatter(zx[:, 0], zy[:, 0], c=col, s=5, alpha=0.7)
    ax.set_xlabel("reading on the X ruler"); ax.set_ylabel("reading on the Y ruler")
    ax.set_title(f"Do the two rulers agree?\ncorrelation = {r:.2f}", fontsize=11.5,
                 color=GREEN if r > 0.5 else RUST)
fig.text(0.5, -0.01, "Linear CCA lays one straight ruler across each cloud and turns them until their readings agree as much as possible. "
         "When the link is curved, no pair of rulers agrees.", ha="center", color=MUTED, fontsize=10.5)
fig.tight_layout()
save(fig, "05_how_linear_cca_works.png")
