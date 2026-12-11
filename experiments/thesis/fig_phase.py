"""Figure 4: the risk of the division, theory and data.

A: rho(mu) = E| (1-p)/p V - U | / E[U] at p = 0.69 for three amounts of
   day-level overdispersion (k = inf is independent dilution), with the five
   ladder supports placed at their own mu and observed ratio.
B: observed ratio against predicted ratio for all 21 cells (two agencies, four
   lags, five supports), log axes, with the 1:1 line.

Output: data/figures/fig_phase.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import figstyle as fs
from w10_phase import expected_abs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(DATA, "figures")

INK = "#1a1a1a"
BLUE = "#2b6cb0"
RED = "#c0392b"
ORANGE = "#e08c1a"
GREEN = "#2e7d5b"


def main():
    os.makedirs(FIG, exist_ok=True)
    d = pd.read_csv(os.path.join(DATA, "theory_vs_data.csv"))
    mus = np.exp(np.linspace(np.log(0.02), np.log(8.0), 60))
    p0 = 0.69

    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.0))

    a = ax[0]
    for k, color, lab, ls in ((np.inf, INK, "independent dilution ($k=\\infty$)", "-"),
                             (2.0, ORANGE, "$k=2$", "--"),
                             (0.5, RED, "$k=0.5$", "-.")):
        lam = mus / (1 - p0)
        rho = [expected_abs((1 - p0) / p0, p0 * l, (1 - p0) * l, k) / m
               for l, m in zip(lam, mus)]
        a.plot(mus, rho, color=color, lw=1.3, ls=ls, label=lab)
    a.axhline(1.0, color="#888888", lw=1, ls=":")
    a.axvline(np.log(2), color="#888888", lw=1, ls="--")

    lad = d[d.source == "ladder"].sort_values("mu")
    a.plot(lad.mu, lad.obs, "o", ms=4.0, color=BLUE, zorder=5,
           label="five supports, observed")
    for r in lad.itertuples():
        a.annotate(r.res, (r.mu, r.obs), textcoords="offset points",
                   xytext=(3, 4), fontsize=6.6, color=BLUE)
    a.set_xscale("log")
    a.set_xlabel("mean unreported mass per unit-day, $\\mu$")
    a.set_ylabel("MAE of the division / MAE of visible counts")
    a.set_title("A. Risk of the division at $p=0.69$", loc="left", fontsize=8.6)
    a.set_ylim(0, 2.1)
    a.legend(frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.4, loc="lower left")
    a.grid(alpha=0.25)

    b = ax[1]
    colors = {"ladder": BLUE, "new york": GREEN, "los angeles": ORANGE}
    marks = {"ladder": "o", "new york": "^", "los angeles": "s"}
    for src, g in d.groupby("source"):
        b.plot(g.pred_k, g.obs, marks[src], ms=4.0, color=colors[src], label=src, alpha=0.85)
    lim = [0.25, 2.4]
    b.plot(lim, lim, color="#888888", lw=1, ls="--")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks([0.3, 0.5, 1.0, 2.0])
    b.set_xticklabels(["0.3", "0.5", "1", "2"])
    b.set_yticks([0.3, 0.5, 1.0, 2.0])
    b.set_yticklabels(["0.3", "0.5", "1", "2"])
    b.minorticks_off()
    b.set_xlim(lim)
    b.set_ylim(lim)
    b.set_xlabel("predicted ratio ($\\mu$, $p$, and one dispersion term)")
    b.set_ylabel("observed ratio")
    b.set_title("B. 21 cells, two agencies, four lags", loc="left", fontsize=8.6)
    b.legend(frameon=False, fontsize=6.8, loc="upper left")
    b.grid(alpha=0.25, which="both")

    fig.tight_layout(pad=0.3)
    out = os.path.join(FIG, "fig_phase.png")
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
