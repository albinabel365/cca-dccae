"""Story / architecture diagrams that do not depend on results."""
import safety  # noqa: F401
import numpy as np
from style import *
from gen import scroll, dial, make_world

# ---------------------------------------------------------------- 01 one sheet, two views
rng = np.random.default_rng(3)
n = 1500
a, b = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
S = np.stack([a, b], 1)
col = sheet_colors(S)
fig = plt.figure(figsize=(13, 4.6))
ax0 = fig.add_subplot(1, 3, 1)
ax0.scatter(a, b, c=col, s=9)
ax0.set_title("The hidden sheet\n(nobody gets to see this)")
ax0.set_xlabel("position along the sheet  a"); ax0.set_ylabel("position across the sheet  b")
ax0.set_aspect("equal")
ax1 = fig.add_subplot(1, 3, 2, projection="3d")
C = scroll(a, b)
ax1.scatter(C[:, 0], C[:, 1], C[:, 2], c=col, s=7, depthshade=False)
ax1.set_title("View X: the sheet rolled into a scroll\n(the predictors)")
ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_zticks([])
ax1.view_init(elev=28, azim=-60)
ax1.set_facecolor(BG)
for p in (ax1.xaxis, ax1.yaxis, ax1.zaxis):
    p.set_pane_color((0.98, 0.97, 0.93, 0)); p.line.set_color((0, 0, 0, 0))
ax2 = fig.add_subplot(1, 3, 3)
D = dial(a, b)
ax2.scatter(D[:, 0], D[:, 1], c=col, s=9)
ax2.set_title("View Y: the sheet read off a dial\n(the targets)")
ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([])
fig.text(0.5, -0.07, "Same colour = same spot on the sheet. Each view bends the sheet its own way, and then both get private junk and noise added.",
         ha="center", color=MUTED, fontsize=10.5)
fig.tight_layout()
save(fig, "01_one_sheet_two_views.png")

# ---------------------------------------------------------------- 02 the CCA ladder
fig, ax = plt.subplots(figsize=(13, 3.9))
ax.set_xlim(0, 13); ax.set_ylim(0, 3.9); ax.axis("off")
items = [("Linear CCA\n(1936)", "finds the best straight\nrulers on each side", SAND, 0.2),
         ("Kernel CCA\n(2000s)", "bends space with ONE fixed\nrecipe (RBF), then rulers", AMBER, 3.45),
         ("Deep CCA (DCCA)\n(2013)", "two neural nets LEARN the\nbends, then rulers", BLUE, 6.7),
         ("DCCAE\n(2015)", "same, plus: each net must be\nable to redraw its own input", GREEN, 9.95)]
for t, d, c, x in items:
    box(ax, (x, 1.35), 2.85, 1.6, t, fc="#FFFFFF", ec=c, lw=2.6, weight="bold", fs=12)
    ax.text(x + 1.42, 0.9, d, ha="center", va="top", fontsize=10, color=MUTED)
for x in (3.05, 6.3, 9.55):
    arrow(ax, (x, 2.15), (x + 0.4, 2.15), color=INK)
ax.text(6.5, 3.55, "Four ways to ask: \"is there a shared story between these two sets of numbers?\"", ha="center", fontsize=13, weight="bold")
fig.tight_layout()
save(fig, "02_cca_ladder.png")

# ---------------------------------------------------------------- 03 architecture: DCCA vs DCCAE
fig, ax = plt.subplots(figsize=(13, 6.4))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.4); ax.axis("off")
# DCCA row (top)
ax.text(0.1, 6.05, "DCCA", fontsize=14, weight="bold", color=BLUE)
box(ax, (0.2, 4.55), 1.5, 0.9, "predictors\nX", fc="#EEF3FA", ec=BLUE)
box(ax, (2.3, 4.55), 2.1, 0.9, "encoder f\n(neural net)", fc="#FFFFFF", ec=BLUE)
box(ax, (5.0, 4.55), 1.6, 0.9, "embedding\nz_x  (4 numbers)", fc="#EEF3FA", ec=BLUE, fs=9.5)
box(ax, (5.0, 3.05), 1.6, 0.9, "embedding\nz_y  (4 numbers)", fc="#EEF3FA", ec=BLUE, fs=9.5)
box(ax, (2.3, 3.05), 2.1, 0.9, "encoder g\n(neural net)", fc="#FFFFFF", ec=BLUE)
box(ax, (0.2, 3.05), 1.5, 0.9, "targets\nY", fc="#EEF3FA", ec=BLUE)
arrow(ax, (1.7, 5.0), (2.3, 5.0)); arrow(ax, (4.4, 5.0), (5.0, 5.0))
arrow(ax, (1.7, 3.5), (2.3, 3.5)); arrow(ax, (4.4, 3.5), (5.0, 3.5))
box(ax, (7.6, 3.65), 2.6, 1.2, "make z_x and z_y\nagree as much as\npossible (correlation)", fc="#FFFFFF", ec=RUST, lw=2.2, fs=10)
arrow(ax, (6.6, 5.0), (7.6, 4.5), color=RUST); arrow(ax, (6.6, 3.5), (7.6, 4.0), color=RUST)
ax.text(10.5, 4.25, "loss = − correlation", fontsize=11.5, color=RUST, weight="bold", va="center")
# DCCAE row (bottom)
ax.text(0.1, 2.55, "DCCAE", fontsize=14, weight="bold", color=GREEN)
box(ax, (0.2, 1.15), 1.5, 0.9, "X", fc="#E8F5F0", ec=GREEN)
box(ax, (2.3, 1.15), 2.1, 0.9, "encoder f", fc="#FFFFFF", ec=GREEN)
box(ax, (5.0, 1.15), 1.6, 0.9, "z_x", fc="#E8F5F0", ec=GREEN)
box(ax, (7.2, 1.15), 2.1, 0.9, "decoder\n(redraw X)", fc="#FFFFFF", ec=GREEN)
box(ax, (9.9, 1.15), 1.5, 0.9, "X̂ ≈ X ?", fc="#E8F5F0", ec=GREEN)
arrow(ax, (1.7, 1.6), (2.3, 1.6)); arrow(ax, (4.4, 1.6), (5.0, 1.6)); arrow(ax, (6.6, 1.6), (7.2, 1.6)); arrow(ax, (9.3, 1.6), (9.9, 1.6))
ax.text(11.6, 1.6, "+ λ · reconstruction\nerror (same for Y)", fontsize=10.5, color=GREEN, weight="bold", va="center")
ax.text(6.5, 0.45, "DCCA keeps only what the two sides share.  DCCAE must also keep enough of each side to redraw it, which the authors argue regularises the nets.",
        ha="center", fontsize=10.5, color=MUTED)
fig.tight_layout()
save(fig, "03_dcca_vs_dccae.png")

# ---------------------------------------------------------------- 04 experiment design
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.set_xlim(0, 13); ax.set_ylim(0, 5.6); ax.axis("off")
box(ax, (0.2, 2.2), 2.1, 1.3, "Hidden sheet\ns = (a, b)\n(never shown to the\nmethods)", fc="#F3ECF7", ec=PLUM, fs=10)
box(ax, (3.2, 3.5), 2.5, 1.3, "X: 12 sensors\nscroll + private junk u\n+ noise", fc="#FFFFFF", ec=BLUE, fs=10)
box(ax, (3.2, 1.0), 2.5, 1.3, "Y: 8 sensors\ndial + private junk v\n+ noise", fc="#FFFFFF", ec=BLUE, fs=10)
arrow(ax, (2.3, 3.1), (3.2, 4.0)); arrow(ax, (2.3, 2.6), (3.2, 1.8))
box(ax, (6.5, 2.0), 2.3, 1.6, "Paired data only\ntrain n = 300 / 1000 / 5000\nvalidation = n\ntest = 20 000", fc="#FFFFFF", ec=INK, fs=10)
arrow(ax, (5.7, 4.1), (6.5, 3.2)); arrow(ax, (5.7, 1.7), (6.5, 2.4))
box(ax, (9.5, 3.6), 3.3, 1.2, "4 methods\nCCA · kernel CCA · DCCA · DCCAE", fc="#E8F5F0", ec=GREEN, fs=10)
arrow(ax, (8.8, 3.1), (9.5, 4.0))
box(ax, (9.5, 0.9), 3.3, 2.1, "Measured on test data only\n• canonical correlations\n• can the shared space recover (a, b)?\n• does private junk leak in?\n• train vs test gap", fc="#FFFFFF", ec=RUST, fs=10)
arrow(ax, (11.15, 3.6), (11.15, 3.0))
ax.text(6.5, 0.35, "20 independent worlds per setting  ·  predictions written down before the run  ·  controls: linear world, shuffled pairs, junk sweep",
        ha="center", fontsize=10.5, color=MUTED)
fig.tight_layout()
save(fig, "04_experiment_design.png")
