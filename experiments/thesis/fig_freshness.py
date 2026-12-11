"""Figure 9: better reporting does not rescue the division.

Simulated by compressing the observed delays (d -> floor(rho*d + u)); the final
30-day counts are unchanged, so only the visible count moves.  The x axis is the
resulting day-0 completion share, the y axis is per cent of the visible-count
error, both lines on the same scale.

Run:  ../../.venv/Scripts/python.exe fig_freshness.py
Out:  data/figures/fig_freshness.png
"""
import os

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(DATA, "figures")


def main():
    d = pd.read_csv(os.path.join(DATA, "freshness.csv"))
    g = d[d.res == "grid"].sort_values("p_city")
    p = d[d.res == "precinct"].sort_values("p_city")

    fig, ax = plt.subplots(figsize=(3.25, 2.6))
    ax.plot(g.p_city, g.harm_pct, "s-", color=fs.C["vermilion"], lw=1.3, ms=3.6,
            label="grid: division vs visible")
    ax.plot(g.p_city, g.gain_pct, "o-", color=fs.C["blue"], lw=1.3, ms=3.6,
            label="grid: median vs visible")
    ax.axhline(0, color="k", lw=0.8)

    ax.set_xlabel("day-0 completion share $p$")
    ax.set_ylabel("change in mean absolute error (\\%)")
    ax.set_title("Faster reporting: the division worsens, the median stops", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.4, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_xlim(g.p_city.min() - 0.01, g.p_city.max() + 0.01)

    fig.tight_layout(pad=0.3)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_freshness.png"), bbox_inches="tight", dpi=300)
    print("saved", os.path.join(FIG, "fig_freshness.png"))
    print(g[["p_city", "harm_pct", "gain_pct", "abs_harm"]].round(3).to_string(index=False))
    print(p[["p_city", "harm_pct", "gain_pct"]].round(3).tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
