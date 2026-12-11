"""S1/S2 -- reporting-delay tensor and truncation (incompleteness) curves.

The record stream is a triangle: an incident that occurred on day d is only
visible after it is reported.  A "vintage" is the set of records with
rpt_dt <= T.  For a day d and a vintage T we observe

    X[d, k] = # incidents on d with rpt_dt - fr_dt = k

and the count visible at vintage T is  sum_{k <= T-d} X[d, k].

This script builds those tensors and quantifies how much of a day's final count
is missing at lags 1, 3, 7, 14, 30, 90, 180 days -- overall, by offence, by
borough and by precinct.

Outputs (in --out):
    truncation_overall.csv     lag -> share of final count visible
    truncation_by_offence.csv
    truncation_by_borough.csv
    truncation_by_precinct.csv
    triangle_summary.json
    figures/truncation.png
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

LAGS = [0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 365]
BIG_OFFENCES = 8  # keep the largest offence types for the by-type table


def load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df["fr_dt"].notna() & df["rpt_dt"].notna()].copy()
    df["delay"] = (df["rpt_dt"] - df["fr_dt"]).dt.days
    df = df[(df["delay"] >= 0) & (df["delay"] <= 3650)]
    df["fr_dt"] = pd.to_datetime(df["fr_dt"])
    # seasonal/administrative units
    df["boro"] = df["boro_nm"].fillna("(unknown)")
    src = df["pct"] if "pct" in df.columns else df["addr_pct_cd"]
    df["pct"] = src.astype("float").fillna(-1).astype(int).astype(str)
    df["ofns"] = df["ofns_desc"].fillna("(unknown)")
    return df


def completion_curve(sub: pd.DataFrame) -> pd.DataFrame:
    """share of a day's final count that is visible at each lag."""
    delay = sub["delay"].to_numpy()
    n = len(delay)
    rows = []
    for k in LAGS:
        # visible at vintage d + k  <=>  delay <= k
        rows.append({"lag_days": k, "share_visible": float((delay <= k).mean()), "n": n})
    out = pd.DataFrame(rows)
    # a few summary numbers
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/nyc_complaints.parquet")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)

    df = load(args.parquet)
    snap = df["rpt_dt"].max()
    summary = {
        "n_records": int(len(df)),
        "fr_min": str(df["fr_dt"].min().date()),
        "fr_max": str(df["fr_dt"].max().date()),
        "rpt_max": str(snap.date()),
    }

    overall = completion_curve(df)
    overall.to_csv(os.path.join(args.out, "truncation_overall.csv"), index=False)

    # by offence (largest N types)
    top = df["ofns"].value_counts().head(BIG_OFFENCES).index
    by_ofns = pd.concat(
        [completion_curve(df[df["ofns"] == o]).assign(ofns=o, n_total=int((df["ofns"] == o).sum())) for o in top]
    )
    by_ofns.to_csv(os.path.join(args.out, "truncation_by_offence.csv"), index=False)

    by_boro = pd.concat(
        [completion_curve(df[df["boro"] == b]).assign(boro=b) for b in sorted(df["boro"].unique())]
    )
    by_boro.to_csv(os.path.join(args.out, "truncation_by_borough.csv"), index=False)

    by_pct = pd.concat(
        [completion_curve(df[df["pct"] == p]).assign(pct=p) for p in sorted(df["pct"].unique())]
    )
    by_pct.to_csv(os.path.join(args.out, "truncation_by_precinct.csv"), index=False)

    # spread of the 7-day completion ratio across space and type -- is a single
    # global multiplier defensible?
    def spread(tbl: pd.DataFrame, key: str, lag: int = 7) -> dict:
        s = tbl[tbl["lag_days"] == lag].set_index(key)["share_visible"]
        s = s[s.index.astype(str) != "(unknown)"]
        return {
            "n_units": int(len(s)),
            "min": float(s.min()),
            "p10": float(s.quantile(0.10)),
            "median": float(s.median()),
            "p90": float(s.quantile(0.90)),
            "max": float(s.max()),
            "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
        }

    summary["completion_at_lag"] = {
        str(k): float(overall.loc[overall["lag_days"] == k, "share_visible"].iloc[0]) for k in (1, 3, 7, 14, 30)
    }
    summary["spread_by_offence_lag7"] = spread(by_ofns, "ofns")
    summary["spread_by_borough_lag7"] = spread(by_boro, "boro")
    summary["spread_by_precinct_lag7"] = spread(by_pct, "pct")

    # ---- figure -----------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    ax.plot(overall["lag_days"], overall["share_visible"] * 100, "o-", color="#c0392b")
    ax.set_xlabel("days since occurrence (lag)")
    ax.set_ylabel("% of final count visible")
    ax.set_title("Overall completion curve")
    ax.set_ylim(0, 101)
    ax.grid(alpha=0.3)
    for k in (1, 7, 30):
        v = float(overall.loc[overall["lag_days"] == k, "share_visible"].iloc[0]) * 100
        ax.annotate(f"lag {k}d: {v:.0f}%", xy=(k, v), xytext=(k + 18, v - 12),
                    fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))

    ax = axes[1]
    for o in top[:6]:
        s = by_ofns[(by_ofns["ofns"] == o) & (by_ofns["lag_days"] <= 60)]
        ax.plot(s["lag_days"], s["share_visible"] * 100, "o-", ms=3, lw=1.2, label=o[:26])
    ax.set_xlabel("days since occurrence (lag)")
    ax.set_ylabel("% of final count visible")
    ax.set_title("By offence type")
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "figures", "truncation.png"), dpi=170)

    with open(os.path.join(args.out, "triangle_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
