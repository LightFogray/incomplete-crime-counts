"""Figure 3: the sign of the division as a function of the count distribution."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(DATA, "figures")
os.makedirs(FIG, exist_ok=True)

d = pd.read_csv(os.path.join(DATA, "scale_curve.csv"))
d = d[d.window == "2023-12"]
p = d.pivot_table(index=["size_m", "shift_m"], columns="est", values="mae").reset_index()
p = p.merge(d[d.est == "raw"][["size_m", "shift_m", "mu"]],
            on=["size_m", "shift_m"], suffixes=("", "_r"))
for e in ("division", "median", "mean"):
    p[e + "_pct"] = 100 * (p[e] / p["raw"] - 1)

fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.75))

cols = {"division": fs.C["vermilion"], "median": fs.C["blue"], "mean": fs.C["orange"]}
style = {"division": ("o", "-"), "median": ("s", "--"), "mean": ("^", ":")}
names = {"division": "divide by completion share", "median": "median estimator",
         "mean": "same model at its mean"}
for e in ("division", "mean", "median"):
    for sh, mk, alpha in ((0, None, 1.0), (1, None, 0.45)):
        sub = p[p.shift_m > 0] if sh else p[p.shift_m == 0]
        mk_, ls_ = style[e]
        ax[0].plot(sub["mu"], sub[e + "_pct"], color=cols[e], marker=mk_,
                   ls=ls_, alpha=alpha, ms=4.2 if not sh else 3.2, lw=1.1,
                   label=names[e] if sh == 0 else None)
ax[0].axhline(0, color="k", lw=0.9)
ax[0].axvline(np.log(2), color="#555555", ls=":", lw=1.2)
ax[0].set_xscale("log")
ax[0].set_xlabel(r"mean unreported mass per unit-day, $\mu$")
ax[0].set_ylabel("MAE relative to visible counts (%)")
ax[0].set_title("A. One ladder of supports, one loss")
ax[0].legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.92,
             edgecolor="none")
ax[0].grid(alpha=0.25)

for i, size in enumerate(sorted(p.size_m.unique())):
    g = p[p.size_m == size]
    ax[1].bar([i], [g["mu"].mean()], width=0.55,
              color=fs.C["blue"], alpha=0.30 + 0.14 * i, label=f"{size} m")
    for v in g["mu"]:
        ax[1].plot([i - 0.16, i + 0.16], [v, v], color="k", lw=0.7)
ax[1].set_xticks([0, 1, 2, 3, 4])
ax[1].set_xticklabels([f"{s} m" for s in sorted(p.size_m.unique())], fontsize=7.4)
ax[1].set_yscale("linear")
ax[1].set_ylim(0, 1.15 * float(p["mu"].max()))
ax[1].set_ylabel(r"$\mu$ per unit-day")
ax[1].set_title("B. The same surface at five cell sizes")
ax[1].grid(alpha=0.25, axis="y")

plt.tight_layout(pad=0.4)
out = os.path.join(FIG, "fig_scale_ladder.png")
plt.savefig(out, dpi=300)
print("saved", out)
print(p[["size_m", "shift_m", "mu", "division_pct", "mean_pct", "median_pct"]].round(2).to_string(index=False))
