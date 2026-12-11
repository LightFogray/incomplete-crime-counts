"""Figure 1 for the delay paper: the reporting triangle, the two scales, and
why the same estimator behaves in opposite directions.

Panel A  completion share by lag, all incidents plus eight offence classes
         (data/triangle_v2.json, computed from the 3.55 M analysed records)
Panel B  realised unreported mass per unit-day at the two supports, k = 0..7,
         primary window (data/mass_numbers.json, dense unit-day lattice)
Panel C  share of unit-days already correct and share with a zero count,
         at lag 0 in the primary window, both supports

Writes data/figures/fig_delay.png
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "figures")
os.makedirs(OUT, exist_ok=True)

LAGS = [0, 1, 3, 7, 14, 30]


def main():
    tri = json.load(open(os.path.join(HERE, "data", "triangle_v2.json")))
    mass = json.load(open(os.path.join(HERE, "data", "mass_numbers.json")))

    comp = [100 * tri["completion"][str(k)] for k in LAGS]
    order = sorted(tri["by_type"], key=lambda t: -tri["by_type"][t]["7"])
    top = order[:8]

    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55))
    x = np.arange(len(LAGS))
    for t in top:
        ax[0].plot(x, [100 * tri["by_type"][t][str(k)] for k in LAGS], "-",
                   lw=0.9, color=fs.C["lightgrey"], zorder=1)
    ax[0].plot([], [], "-", color=fs.C["lightgrey"], lw=0.9,
               label="eight offence classes")
    ax[0].plot(x, comp, "o-", color="#1f3f6e", lw=2.6, ms=6, zorder=5,
               label="all incidents")
    ax[0].set_xticks(x, [str(k) for k in LAGS])
    ax[0].set_xlabel("Reporting lag $k$ (days)")
    ax[0].set_ylabel("Incidents reported by lag $k$ (%)")
    ax[0].set_title("A. Reporting triangle", fontsize=8.6)
    ax[0].set_ylim(30, 102)
    ax[0].legend(fontsize=6.8, loc="lower right", frameon=True, framealpha=1.0, edgecolor="none")
    ax[0].grid(alpha=0.25)

    ks = [0, 1, 3, 7]
    prec = [mass["pct"]["w2"][f"k{k}"]["mu_real"] for k in ks]
    grid = [mass["cell"]["w2"][f"k{k}"]["mu_real"] for k in ks]
    ax[1].plot(range(len(ks)), prec, "s-", color="#b03a2e", lw=2.2, ms=6,
               label="police precinct (78 units)")
    ax[1].plot(range(len(ks)), grid, "^-", color="#2e6da4", lw=2.2, ms=6,
               label="0.01° grid cell (945 units)")
    ax[1].axhline(1.0, color="k", ls=":", lw=1.2)
    ax[1].text(0.15, 0.62, "one incident per unit-day", fontsize=6.4, ha="left")
    ax[1].set_yscale("log")
    ax[1].set_xticks(range(len(ks)), [str(k) for k in ks])
    ax[1].set_xlabel("Reporting lag $k$ (days)")
    ax[1].set_ylabel("Unreported mass per unit-day\n(incidents, log scale)")
    ax[1].set_ylim(0.03, 60.0)
    ax[1].legend(fontsize=6.2, loc="upper center", ncol=1, frameon=False,
                 handletextpad=0.5, borderaxespad=0.2)
    ax[1].set_title("B. Unreported mass, two supports", fontsize=8.6)
    ax[1].grid(alpha=0.25, which="both")

    lab = ["precinct", "grid cell"]
    comp0 = [100 * mass["pct"]["w2"]["k0"]["share_complete"],
             100 * mass["cell"]["w2"]["k0"]["share_complete"]]
    zero0 = [100 * mass["pct"]["w2"]["k0"]["share_zero"],
             100 * mass["cell"]["w2"]["k0"]["share_zero"]]
    xi = np.arange(2)
    ax[2].bar(xi - 0.19, comp0, width=0.36, color="#2e6da4",
              label="already correct")
    ax[2].bar(xi + 0.19, zero0, width=0.36, color="#9db8d6",
              label="count is zero")
    for i in range(2):
        ax[2].text(xi[i] - 0.19, comp0[i] + 1.5, f"{comp0[i]:.1f}%",
                   ha="center", fontsize=7.6, fontweight="bold")
        ax[2].text(xi[i] + 0.19, zero0[i] + 1.5, f"{zero0[i]:.1f}%",
                   ha="center", fontsize=7.6, color=fs.C["black"])
    ax[2].set_xticks(xi, lab)
    ax[2].set_ylim(0, 90)
    ax[2].set_ylabel("Share of unit-days at lag 0 (%)")
    ax[2].set_title("C. Unit-days already correct", fontsize=8.6)
    ax[2].text(1 - 0.19, comp0[1] / 2, "already\ncorrect", rotation=90, ha="center",
               va="center", color="white", fontsize=6.2)
    ax[2].text(1 + 0.19, zero0[1] / 2, "count\nis zero", rotation=90, ha="center",
               va="center", color="#1f1f1f", fontsize=6.2)
    ax[2].grid(alpha=0.25, axis="y")

    fig.tight_layout(pad=0.3)
    p = os.path.join(OUT, "fig_delay.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)
    print("completion", [round(c, 1) for c in comp])
    print("precinct mu", [round(v, 2) for v in prec])
    print("grid mu", [round(v, 2) for v in grid])
    print("complete/zero", [round(c, 1) for c in comp0], [round(c, 1) for c in zero0])


if __name__ == "__main__":
    main()
