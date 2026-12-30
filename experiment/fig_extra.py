"""00 TL;DR card, 18 scorecard of pre-registered predictions, 19 decision guide."""
import safety  # noqa: F401
import json
from style import *

S = json.load(open("results/summary.json"))
H = S["H"]

# ---------------------------------------------------------------- 00 TL;DR card
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.set_xlim(0, 13); ax.set_ylim(0, 3.6); ax.axis("off")
cards = [("0.06", "linear CCA\n(out of 4)", SAND), ("3.69", "deep CCA\n(out of 4)", BLUE), ("0.84 vs 0.88", "hidden cause recovered:\ndeep CCA vs a model shown the answers", GREEN),
         ("+0.15", "autoencoder bonus with\nonly 300 pairs (≈0 at 5000)", PLUM)]
for i, (big, small, c) in enumerate(cards):
    x = 0.2 + i * 3.2
    box(ax, (x, 0.35), 3.0, 2.55, "", fc="#FFFFFF", ec=c, lw=2.4)
    ax.text(x + 1.5, 2.15, big, ha="center", va="center", fontsize=25, weight="bold", color=c)
    ax.text(x + 1.5, 1.05, small, ha="center", va="center", fontsize=10.5, color=INK)
ax.text(6.5, 3.35, "TL;DR: shared correlation on 20 000 new pairs (n = 1000 training pairs, 20 worlds)", ha="center", fontsize=12.5, weight="bold")
save(fig, "00_tldr_key_numbers.png")

# ---------------------------------------------------------------- 18 scorecard
text = {
    "H1": "Linear CCA is blind to the curved link (ρ-sum < 0.25 at every n)",
    "H2": "Deep CCA recovers the hidden sheet (R² ≥ 0.85 at n = 5000)",
    "H3": "Autoencoder helps at n = 300 (> +0.05), not at n = 5000 (±0.05)",
    "H4": "Autoencoder pulls private junk into the shared space, rising with λ",
    "H5": "Kernel CCA wins with little data, deep CCA with lots",
    "H6": "In a straight-line world, deep CCA loses nothing to CCA",
    "H7": "Shuffled pairs: test correlation stays ≈ 0 while nets memorise",
    "H8": "Autoencoder's sheet advantage shrinks as junk grows",
    "H9": "DCCA with linear nets reproduces linear CCA (within 0.02)",
}
res = {
    "H1": "0.03 / 0.06 / 0.09", "H2": "DCCA 0.89, DCCAE 0.87", "H3": "+0.15 / +0.02 / −0.01",
    "H4": "−0.05 → 0.06 → 0.19 (λ 0, 1, 10)", "H5": "deep won at every n (+0.52 at 300)", "H6": "deep 3.94 vs CCA 1.98",
    "H7": "test |ρ₁| ≤ 0.08; train ρ₁ 0.80", "H8": "+0.016 / +0.022 / −0.002", "H9": "−0.008",
}
order = ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9"]
fig, ax = plt.subplots(figsize=(14, 6.2))
ax.set_xlim(0, 14); ax.set_ylim(0, len(order) + 1.2); ax.axis("off")
held = sum(H[k][0] for k in order)
ax.text(0.1, len(order) + 0.7, f"Written down before the run: {held} of {len(order)} predictions held", fontsize=14, weight="bold")
for i, k in enumerate(order):
    y = len(order) - i - 0.2
    ok = H[k][0]
    ax.add_patch(FancyBboxPatch((0.1, y - 0.36), 13.8, 0.72, boxstyle="round,pad=0.01,rounding_size=0.08",
                                fc="#EEF6F2" if ok else "#FBEDE7", ec="none"))
    ax.text(0.35, y, k, fontsize=11, weight="bold", va="center")
    ax.text(1.0, y, text[k], fontsize=10.5, va="center")
    ax.text(8.55, y, res[k], fontsize=9.5, va="center", color=MUTED)
    ax.text(13.7, y, "held" if ok else "did not hold", fontsize=10.5, weight="bold", va="center", ha="right", color=GREEN if ok else RUST)
save(fig, "18_scorecard.png")

# ---------------------------------------------------------------- 19 decision guide
fig, ax = plt.subplots(figsize=(13, 6.3))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.3); ax.axis("off")
box(ax, (3.9, 5.05), 5.2, 0.9, "Two sets of measurements on the same things.\nIs there a shared story?", fc="#FFFFFF", ec=INK, fs=10.5, weight="bold")
box(ax, (0.3, 3.2), 3.6, 1.1, "Start with linear CCA\n(seconds, readable weights)", fc="#F4EFE4", ec=SAND, fs=10.5)
box(ax, (4.7, 3.2), 3.6, 1.1, "Weak result but you suspect a link?\nTry kernel CCA (quick nonlinear check)", fc="#FFF6E6", ec=AMBER, fs=10)
box(ax, (9.1, 3.2), 3.6, 1.1, "Kernel CCA finds something?\nGo deep: DCCA", fc="#EEF3FA", ec=BLUE, fs=10.5)
arrow(ax, (6.5, 5.05), (2.1, 4.3)); arrow(ax, (3.9, 3.75), (4.7, 3.75)); arrow(ax, (8.3, 3.75), (9.1, 3.75))
box(ax, (5.9, 0.6), 3.3, 1.6, "Few pairs (hundreds)?\n→ DCCAE, λ ≈ 1\n(λ ≈ 10 if you cannot\nearly-stop)", fc="#E8F5F0", ec=GREEN, fs=10.5)
box(ax, (9.6, 0.6), 3.1, 1.6, "Thousands of pairs and you\nwant a CLEAN shared space?\n→ plain DCCA\n(the AE lets private junk in)", fc="#FFFFFF", ec=BLUE, fs=10)
arrow(ax, (10.9, 3.2), (7.55, 2.2)); arrow(ax, (10.9, 3.2), (11.15, 2.2))
box(ax, (0.3, 0.6), 4.9, 1.6, "Always: judge on held-out pairs,\nrun a shuffled-pairs check,\nand probe what the shared readings contain", fc="#FBEDE7", ec=RUST, fs=10.5)
ax.text(6.5, 6.15, "A field guide from this experiment (one synthetic world - test it on yours)", ha="center", fontsize=12.5, weight="bold")
save(fig, "19_field_guide.png")
