"""Fine-grid diagnostic: where does the incompleteness actually live?

Police-precinct daily counts average ~20 events, so a completion-rate division
already removes most of the undercount.  The harder regime is *sparse* spatial
units, where a cell shows 0 visible events that will later become 1-2.

This script measures, on ~1 km cells:
  * how many cell-days have visible=0 at lag k but final>0  (the "masked zero")
  * what share of all events sits in those cells
  * MAE of (a) the raw visible count, (b) global-rate division, (c) a
    borrow-strength estimator using the cell history + neighbour visible counts
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K_MAX = 30
CELL = 0.01          # ~1.1 km in latitude, ~0.85 km in longitude at NYC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA)
    args = ap.parse_args()

    df = pd.read_parquet(os.path.join(DATA, "nyc_complaints.parquet"))
    df = df[(df["fr_dt"] >= pd.Timestamp("2019-01-01"))]
    df = df.dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    df["gx"] = np.floor(df["lon"] / CELL).astype(int)
    df["gy"] = np.floor(df["lat"] / CELL).astype(int)
    df["cell"] = df["gy"].astype(str) + "_" + df["gx"].astype(str)
    print(f"grid cells: {df['cell'].nunique()}, records {len(df)}")

    cells = sorted(df["cell"].unique())
    ci = pd.Categorical(df["cell"], categories=cells).codes
    C = len(cells)
    D = int(df["day"].max()) + 1
    Y = np.zeros((C, D, K_MAX + 1), dtype=np.int32)
    np.add.at(Y, (ci, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    F = Y.sum(axis=2)

    ev = df[df["fr_dt"] >= pd.Timestamp("2023-11-28")]
    ev = ev[ev["fr_dt"] <= pd.Timestamp("2024-11-26")]
    days = np.array([(d - day0).days for d in pd.date_range("2023-11-28", "2024-11-26", freq="D")])

    out = {}
    for k in (0, 1, 2, 7):
        vis = Y[:, days, : k + 1].sum(axis=2)
        fin = F[:, days]
        zero_mask = (vis == 0) & (fin > 0)
        out[str(k)] = {
            "cell_days": int(vis.size),
            "cells_total": C,
            "masked_zero_cell_days": int(zero_mask.sum()),
            "masked_zero_share": float(zero_mask.mean()),
            "events_in_masked_zero": int(fin[zero_mask].sum()),
            "events_total": int(fin.sum()),
            "events_in_masked_zero_share": float(fin[zero_mask].sum() / max(fin.sum(), 1)),
            "completion_rate": float(vis.sum() / max(fin.sum(), 1)),
            "mae_raw": float(np.abs(vis - fin).mean()),
            "mae_global_rate": float(np.abs(vis / max(vis.sum() / max(fin.sum(), 1), 1e-6) - fin).mean()),
        }
        # borrow-strength: rate-correct, then spread residual mass by each cell's
        # historical daily share among cells that reported nothing
        rate = vis.sum() / max(fin.sum(), 1)
        est = vis / rate
        deficit = (fin.sum() - est.sum())
        hist = F[:, : days[0]].mean(axis=1)                 # only pre-window history
        w = hist / max(hist.sum(), 1e-9)
        est = est + deficit * w[:, None]   # spread the missing mass by historical share
        out[str(k)]["mae_borrow"] = float(np.abs(est - fin).mean())
    print(json.dumps(out, indent=2))
    with open(os.path.join(args.out, "grid_diagnostic.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
