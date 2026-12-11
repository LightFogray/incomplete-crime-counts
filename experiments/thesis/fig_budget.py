"""Figure for the applied paper: budget ladder + scale boundary."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
FIG = os.path.join(D, "figures")
os.makedirs(FIG, exist_ok=True)

w2 = pd.read_csv(os.path.join(D, "w2_budget.csv"))
w1 = pd.read_csv(os.path.join(D, "w1_robust.csv"))

fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.15))

# ---- A: budget ladder
order = ["k=0", "k=1", "k=2", "k=3", "oracle"]
pool = w2.groupby("state")["mae"].mean().reindex(order)
colors = ["#BDBDBD", "#9ECAE1", "#6BAED6", "#2171B5", fs.C["vermilion"]]
bars = ax[0].bar(range(len(order)), pool.values, color=colors, width=0.62)
for i, (b, v) in enumerate(zip(bars, pool.values)):
    ax[0].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontsize=6.8)
base = pool["k=0"]
for i, v in enumerate(pool.values):
    if i:
        ax[0].text(i, base + 0.9, f"{100*(1-v/base):+.1f}%", ha="center",
                   fontsize=6.8, color="#333333")
ax[0].set_xticks(range(len(order)))
ax[0].set_xticklabels(["visible\n(lag 0)", "recon.\n1 day", "recon.\n2 days",
                       "recon.\n3 days", "oracle\n(final)"], fontsize=6.8)
ax[0].set_ylim(0, base * 1.12)
ax[0].set_ylabel("7-day forecast MAE (incidents)")
ax[0].set_title("A. Delay costs 8.1% of forecast error;\nreconstruction recovers all of it", fontsize=8.0)
ax[0].grid(axis="y", alpha=0.25)
ax[0].set_axisbelow(True)

# ---- B: scale boundary
sub = w1[(w1.subset == "all")]
for res, ls in (("precinct", "-"), ("grid", "--")):
    s = sub[sub.res == res]
    for est, c, mk in (("rate_unit", fs.C["vermilion"], "s"), ("nb_median", fs.C["blue"], "^")):
        m = s[s.est == est].groupby("lag")["mae"].mean()
        ref = s[s.est == "raw"].groupby("lag")["mae"].mean()
        ax[1].plot(m.index, 100 * (m / ref - 1), ls, color=c, marker=mk, ms=3.0,
                   label=f"{res}: {'divide by p' if est=='rate_unit' else 'discrete median'}")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].text(6.95, 6.0, "visible counts = reference", ha="right", fontsize=6.2, color="#444444")
ax[1].set_xlabel("reporting lag k (days)")
ax[1].set_ylabel("MAE relative to visible counts (%)")
ax[1].set_title("B. Same estimator, two scales:\ndivision helps at precinct, hurts at grid", fontsize=8.0)
ax[1].legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.30),
             ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.5)
ax[1].grid(alpha=0.25)

fig.tight_layout()
out = os.path.join(FIG, "fig_budget_boundary.png")
fig.savefig(out, bbox_inches="tight", dpi=300)
print("saved", out)
