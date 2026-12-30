"""01b: how many dimensions live where (hidden sheet -> notebooks -> shared readings)."""
import safety  # noqa: F401
from style import *

fig, ax = plt.subplots(figsize=(13.5, 5.9))
ax.set_xlim(0, 13.5); ax.set_ylim(0, 5.9); ax.axis("off")
ax.text(6.75, 5.6, "How many numbers live where?  A 2-D sheet, hidden inside 12-D and 8-D notebooks", ha="center", fontsize=13, weight="bold")

# hidden sheet
box(ax, (0.2, 2.35), 2.1, 1.3, "Hidden sheet\n2 numbers\n(a, b)", fc="#F3ECF7", ec=PLUM, fs=11, weight="bold")
# junk
box(ax, (0.2, 4.15), 2.1, 0.85, "X's private junk\n2 numbers (u)", fc="#FBEDE7", ec=RUST, fs=9.5)
box(ax, (0.2, 1.0), 2.1, 0.85, "Y's private junk\n2 numbers (v)", fc="#FBEDE7", ec=RUST, fs=9.5)
# curved views
box(ax, (3.1, 3.45), 2.2, 1.0, "rolled into a scroll\n(3 curved numbers)", fc="#FFFFFF", ec=BLUE, fs=10)
box(ax, (3.1, 1.55), 2.2, 1.0, "read off a dial\n(2 curved numbers)", fc="#FFFFFF", ec=BLUE, fs=10)
arrow(ax, (2.3, 3.2), (3.1, 3.9)); arrow(ax, (2.3, 2.8), (3.1, 2.05))
# notebooks
box(ax, (6.1, 3.3), 2.4, 1.3, "Notebook X\n12 sensors\n(+ noise on each)", fc="#EEF3FA", ec=BLUE, fs=10.5, weight="bold")
box(ax, (6.1, 1.4), 2.4, 1.3, "Notebook Y\n8 sensors\n(+ noise on each)", fc="#EEF3FA", ec=BLUE, fs=10.5, weight="bold")
arrow(ax, (5.3, 3.95), (6.1, 3.95)); arrow(ax, (5.3, 2.05), (6.1, 2.05))
arrow(ax, (2.3, 4.55), (6.1, 4.35), color=RUST, rad=-0.08); arrow(ax, (2.3, 1.45), (6.1, 1.65), color=RUST, rad=0.08)
ax.text(4.2, 4.95, "mixed in", color=RUST, fontsize=9.5, ha="center")
ax.text(4.2, 0.95, "mixed in", color=RUST, fontsize=9.5, ha="center")
# methods -> readings
box(ax, (9.3, 3.3), 1.6, 1.3, "method\n(ruler, kernel\nor network)", fc="#FFFFFF", ec=INK, fs=9.5)
box(ax, (9.3, 1.4), 1.6, 1.3, "method\n(ruler, kernel\nor network)", fc="#FFFFFF", ec=INK, fs=9.5)
arrow(ax, (8.5, 3.95), (9.3, 3.95)); arrow(ax, (8.5, 2.05), (9.3, 2.05))
box(ax, (11.6, 3.3), 1.75, 1.3, "4 shared\nreadings", fc="#E8F5F0", ec=GREEN, fs=10.5, weight="bold")
box(ax, (11.6, 1.4), 1.75, 1.3, "4 shared\nreadings", fc="#E8F5F0", ec=GREEN, fs=10.5, weight="bold")
arrow(ax, (10.9, 3.95), (11.6, 3.95)); arrow(ax, (10.9, 2.05), (11.6, 2.05))
arrow(ax, (12.47, 3.3), (12.47, 2.7), color=GREEN, style="<|-|>")
ax.text(12.6, 3.0, "agree?", color=GREEN, fontsize=10, weight="bold", va="center")
ax.text(6.75, 0.35, "12 sensors, but only 2 hidden numbers are shared: the data is a thin curved surface (a 'manifold') inside a 12-D space.\n"
        "The methods squeeze each notebook back down to 4 readings: the sheet itself, plus curved echoes of it (like a² or a·b) that are also shared.",
        ha="center", fontsize=10, color=MUTED, va="center")
save(fig, "01b_how_many_dimensions.png")
