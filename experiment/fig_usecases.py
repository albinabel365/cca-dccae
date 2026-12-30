"""00b: where deep CCA is useful in the real world (table as an image, because Medium has no tables)."""
import safety  # noqa: F401
from style import *

rows = [
    ("Speech recognition", "audio of speech", "tongue and lip\nsensor tracks", "speech features that stay robust when\nonly the audio is available later", "published"),
    ("Image and text search", "photos", "their captions", "search pictures with words,\nand words with pictures", "published"),
    ("Languages", "word meanings in\none language", "word meanings in\nanother language", "one shared meaning space;\nmatch words without a dictionary", "published"),
    ("Hearing and the brain", "EEG brain signals", "the speech a\nperson hears", "tell which speaker a listener\nis paying attention to", "published"),
    ("Medicine (omics)", "gene activity", "proteins, methylation\nor scans", "shared disease axes and patient\nsubgroups across lab tests", "active research"),
    ("Satellites", "optical image", "radar image of\nthe same place", "spot real change when the two\nsensors 'see' differently", "active research"),
    ("Factories", "process sensors", "product quality\nmeasurements", "early warning that quality is\ndrifting, before the lab test", "natural fit"),
    ("Geoscience", "well logs", "seismic attributes\nat the wells", "carry rock properties from the\nwells out into the seismic", "natural fit"),
]
head = ("Where", "View 1 (X)", "View 2 (Y)", "What the shared space gives you", "Status")
xs = [0.15, 2.55, 4.75, 7.05, 10.95]          # column left edges
ws = [2.3, 2.1, 2.2, 3.8, 1.9]
STATUS = {"published": GREEN, "active research": AMBER, "natural fit": BLUE}

H = len(rows) * 0.82 + 1.9
fig, ax = plt.subplots(figsize=(13.2, H))
ax.set_xlim(0, 13); ax.set_ylim(0, H); ax.axis("off")
ax.text(0.15, H - 0.35, "Where deep CCA earns its keep: two views of the same things, linked by a curve",
        fontsize=13.5, weight="bold", va="center")
y0 = H - 1.05
for x, w, t in zip(xs, ws, head):
    ax.text(x + 0.08, y0, t, fontsize=10.5, weight="bold", color=MUTED, va="center")
ax.plot([0.15, 12.85], [y0 - 0.3, y0 - 0.3], color=MUTED, lw=1)
for i, r in enumerate(rows):
    y = y0 - 0.75 - i * 0.82
    if i % 2 == 0:
        ax.add_patch(FancyBboxPatch((0.15, y - 0.38), 12.7, 0.76, boxstyle="round,pad=0,rounding_size=0.06", fc="#F3EDE0", ec="none"))
    for j, (x, t) in enumerate(zip(xs, r)):
        if j == 4:
            c = STATUS[t]
            ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.19), 1.75, 0.38, boxstyle="round,pad=0,rounding_size=0.12", fc=c, ec="none"))
            ax.text(x + 0.92, y, t, fontsize=9, color="white", weight="bold", ha="center", va="center")
        else:
            ax.text(x + 0.08, y, t, fontsize=10 if j else 10.5, weight="bold" if j == 0 else "normal", va="center", linespacing=1.15)
ax.text(0.15, 0.3, "published = peer-reviewed deep CCA / DCCAE examples exist;  active research = recent papers, not yet routine;  "
        "natural fit = classic CCA is used there and the link is often curved.", fontsize=9, color=MUTED, va="center")
save(fig, "00b_real_world_uses.png")
