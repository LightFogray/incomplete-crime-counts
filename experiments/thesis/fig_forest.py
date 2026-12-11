"""Figure 6: bootstrap contrasts as a dot-and-interval plot.

Reads data/boot_ci.csv (block bootstrap over 7-day time blocks and over time x
unit) and draws the relative change in mean absolute error for the three
contrasts at both supports. One panel, 3.25 in wide, Okabe-Ito colours.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import figstyle as fs

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT / "data" / "boot_ci.csv")

rows = [
    ("grid", "division - raw", "grid\ndivision vs visible"),
    ("grid", "median - raw", "grid\nmedian vs visible"),
    ("precinct", "division - raw", "precinct\ndivision vs visible"),
    ("precinct", "median - raw", "precinct\nmedian vs visible"),
    ("grid", "median - division", "grid\nmedian vs division"),
    ("precinct", "median - division", "precinct\nmedian vs division"),
]
schemes = [("time blocks (7 d)", fs.C["blue"], "o", "time blocks"),
           ("two-way (time x unit)", fs.C["orange"], "D", "time by unit")]

fig, ax = plt.subplots(figsize=(4.3, 2.8))
offsets = {"time blocks (7 d)": 0.13, "two-way (time x unit)": -0.13}
for k, (support, contrast, label) in enumerate(rows):
    y = len(rows) - 1 - k
    for scheme, colour, marker, _ in schemes:
        r = data[(data.support == support) & (data.contrast == contrast)
                 & (data.scheme == scheme)].iloc[0]
        yy = y + offsets[scheme]
        ax.plot([r.rel_lo, r.rel_hi], [yy, yy], color=colour, lw=1.3,
                solid_capstyle="round", alpha=0.95)
        ax.plot([r.rel_pct], [yy], marker=marker, ms=3.8, color=colour,
                mec="white", mew=0.4, zorder=5)

ax.axvline(0, color="#666666", lw=0.8, ls=(0, (2, 2)))
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([lab for _, _, lab in rows][::-1], fontsize=7.4)
ax.set_ylim(-0.75, len(rows) - 0.1)
ax.set_xlabel("change in mean absolute error (%)")
ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

handles = [plt.Line2D([], [], color=c, marker=m, ms=4.2, lw=1.4, label=lab)
           for _, c, m, lab in schemes]
ax.legend(handles=handles, fontsize=6.0, loc="upper left", frameon=False,
          handletextpad=0.4, borderaxespad=0.2)
plt.tight_layout(pad=0.3)

out = ROOT / "data" / "figures" / "fig_forest.png"
fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
print("saved", out)
