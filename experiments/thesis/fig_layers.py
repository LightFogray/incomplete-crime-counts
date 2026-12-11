"""Figure 5: the estimation layer and the decision layer move in opposite directions.

Panel A: relative MAE of the median estimator against the visible count, by support
         (three windows, both grid origins averaged).
Panel B: coverage gain of the same estimators over the visible count at the decision
         layer, 10% budget, lag 0 (three windows).

The two panels use the same supports, the same records and the same three windows;
they differ in the question asked.  A: how much smaller is the error of the count.
B: how many more of next week's incidents does the selected set contain.

Run:  ../../.venv/Scripts/python.exe fig_layers.py
Out:  data/figures/fig_layers.png
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(DATA, "figures")
SIZES = [250, 500, 1000, 2000, 4000]



def est_gain():
    d = pd.read_csv(os.path.join(DATA, "scale_curve.csv"))
    d = d[(d["lag"] == 0)]
    g = d.groupby(["size_m", "est"])["mae"].mean().unstack()
    out = {"size": [], "median": [], "mean": [], "division": []}
    for s in SIZES:
        out["size"].append(s)
        for e in ("median", "mean", "division"):
            out[e].append(100 * (g.loc[s, e] / g.loc[s, "raw"] - 1))
    return pd.DataFrame(out)


def dec_gain():
    d = pd.read_csv(os.path.join(DATA, "decision_summary.csv"))
    d["support"] = d["support"].astype(str)
    d = d[(d["lag"] == 0) & (d["hist"] == 1) & (d["budget"] == 0.10)]
    p = d.pivot_table(index="support", columns="est", values="cov")
    out = {"label": [], "median": [], "mean": [], "division": [], "raw": []}
    for s in SIZES + ["precinct"]:
        out["label"].append(str(s))
        for e in ("median", "mean", "division"):
            out[e].append(100 * (p.loc[str(s), e] - p.loc[str(s), "raw"]))
        out["raw"].append(100 * p.loc[str(s), "raw"])
    return pd.DataFrame(out)


def main():
    a = est_gain()
    b = dec_gain()

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75))
    ax = axes[0]
    x = np.arange(len(a))
    for col, style, colr in (("median", "o-", fs.C["blue"]), ("mean", "s--", fs.C["orange"]),
                             ("division", "^:", fs.C["vermilion"])):
        ax.plot(x, a[col], style, lw=1.3, ms=4.2, color=colr,
                label={"median": "median", "mean": "model mean", "division": "division"}[col])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} m" for s in a["size"]])
    ax.set_ylabel("MAE relative to the visible count (\\%)")
    ax.set_title("A. Error of the count, three-window average", fontsize=8.6)
    ax.legend(frameon=False, fontsize=6.8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    x = np.arange(len(b))
    for col, style, colr in (("median", "o-", fs.C["blue"]), ("mean", "s--", fs.C["orange"]),
                             ("division", "^:", fs.C["vermilion"])):
        ax.plot(x, b[col], style, lw=1.3, ms=4.2, color=colr,
                label={"median": "median", "mean": "model mean", "division": "division"}[col])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} m" if s != "precinct" else "precinct" for s in b["label"]])
    ax.set_ylabel("incident coverage gain (percentage points)")
    ax.set_title("B. What the selection captures", fontsize=8.6)
    ax.legend(frameon=False, fontsize=6.8)
    ax.grid(alpha=0.25)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.3)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_layers.png"), bbox_inches="tight", dpi=300)
    print("est gain (%):")
    print(a.round(2).to_string(index=False))
    print("decision gain (pp):")
    print(b.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
