"""Figures for the nowcast pilot."""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(DATA, "figures")
os.makedirs(FIG, exist_ok=True)

overall = pd.read_csv(os.path.join(DATA, "truncation_overall.csv"))
by_off = pd.read_csv(os.path.join(DATA, "truncation_by_offence.csv"))
met = pd.read_csv(os.path.join(DATA, "nowcast_metrics.csv"))
gbm = pd.read_csv(os.path.join(DATA, "gbm_metrics.csv"))
fc = pd.read_csv(os.path.join(DATA, "joint_forecast_metrics.csv"))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

ax = axes[0]
o = overall.rename(columns={"lag_days": "lag", "share_visible": "completion"}).sort_values("lag")
o = o[o.lag <= 60]
ax.plot(o.lag, 100 * o.completion, "o-", ms=3, color="#c0392b")
for lag in (1, 7, 30):
    r = o[o.lag == lag]
    if len(r):
        ax.annotate(f"lag {lag}d: {100*r.completion.iloc[0]:.0f}%",
                    (lag, 100 * r.completion.iloc[0]),
                    textcoords="offset points", xytext=(8, -12), fontsize=8)
ax.set_xlabel("days since occurrence (lag)")
ax.set_ylabel("% of final count visible")
ax.set_title("A. Reporting completion (NYC, 2019-2025)")
ax.grid(alpha=0.25)

ax = axes[1]
gp = gbm.pivot(index="lag", columns="est", values="mae_pos")
for name, col, style in [("B0 raw", "B0", "o-"), ("B1 global rate", "B1", "o-"),
                         ("B3 precinct rate", "B3", "o-"), ("GBM (learned)", "GBM", "s--")]:
    ax.plot(gp.index, gp[col], style, ms=5, label=name,
            color={"B0": "#7f7f7f", "B1": "#1f77b4", "B3": "#2ca02c", "GBM": "#d62728"}[col])
ax.set_xlabel("days since occurrence (lag)")
ax.set_ylabel("MAE of precinct-day count")
ax.set_title("B. Nowcast error by lag (same evaluation subset)")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
order = ["raw", "naive2", "gbm", "oracle"]
labels = {"raw": "raw\n(no correction)", "naive2": "rate division\n(2 days)", "gbm": "GBM\n(2 days)", "oracle": "oracle\n(full report)"}
cols = {"raw": "#7f7f7f", "naive2": "#1f77b4", "gbm": "#d62728", "oracle": "#2ca02c"}
fc = fc.set_index("arm")
ax.bar([labels[a] for a in order], [fc.loc[a, "mae"] for a in order],
       color=[cols[a] for a in order])
for i, a in enumerate(order):
    ax.text(i, fc.loc[a, "mae"] + 0.15, f"{fc.loc[a,'mae']:.2f}\n({100*fc.loc[a,'gain_vs_raw']:+.1f}%)",
            ha="center", fontsize=8)
ax.set_ylabel("MAE of next-7-day total")
ax.set_title("C. Downstream value: 7-day-ahead forecast")
ax.set_ylim(0, 28)
ax.grid(alpha=0.25, axis="y")

fig.tight_layout()
fig.savefig(os.path.join(FIG, "nowcast_pilot.png"), dpi=170, bbox_inches="tight")
print("wrote", os.path.join(FIG, "nowcast_pilot.png"))
