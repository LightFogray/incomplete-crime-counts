"""Recount the sample arithmetic and the coordinate-duplication numbers.

These are the prose numbers in Sections 3.1 and 6.4 that were previously
computed by hand in a scratch session and therefore could not be checked by
anyone reading the manuscript. This script recomputes them from
experiments/nowcast/data/nyc_complaints.parquet and writes
data/sample_audit.json.

Run from experiments/thesis:
    ../../.venv/Scripts/python.exe sample_audit.py
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data", "sample_audit.json")

K_MAX = 30
START = pd.Timestamp("2019-01-01")


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "lat", "lon"])
    out = {"rows_raw": int(len(df))}

    # --- triangle sample: every record, no coordinate or length filter
    fr = df["fr_dt"].dt.normalize()
    lag = (df["rpt_dt"].dt.normalize() - fr).dt.days
    before = fr < START
    negative = lag < 0
    tri = df[~before & ~negative]
    out["rows_before_2019"] = int(before.sum())
    out["rows_negative_delay"] = int(negative.sum())
    out["rows_triangle"] = int(len(tri))
    out["rows_beyond_30_days"] = int((lag[~before & ~negative] > K_MAX).sum())
    out["share_beyond_30_days"] = float(
        (lag[~before & ~negative] > K_MAX).mean()
    )

    # --- estimation sample: coordinates required, delay capped at 30 days
    est = tri[tri["lat"].notna() & tri["lon"].notna()]
    out["rows_no_coordinates"] = int(len(tri) - len(est))
    out["rows_over_30_days"] = int((lag[est.index] > K_MAX).sum())
    out["rows_estimation"] = int((lag[est.index] <= K_MAX).sum())

    # completion shares on the triangle sample, for the Figure 1 panel
    k = lag[tri.index]
    out["share_k0"] = float((k == 0).mean())
    out["share_k1"] = float((k <= 1).mean())
    out["share_k3"] = float((k <= 3).mean())
    out["share_k7"] = float((k <= 7).mean())
    out["share_k30"] = float((k <= 30).mean())

    # --- coordinate duplication (Section 6.4).  Reported on every record that
    # carries a coordinate, which is the base the manuscript quotes.
    pts = df.dropna(subset=["lat", "lon"])
    key = (np.round(pts["lat"].to_numpy(), 6).astype(str) + "_" +
           np.round(pts["lon"].to_numpy(), 6).astype(str))
    uniq, counts = np.unique(key, return_counts=True)
    shared = counts > 1
    out["rows_with_coordinates"] = int(len(key))
    out["distinct_coordinates"] = int(len(uniq))
    out["share_records_sharing_a_coordinate"] = float(
        counts[shared].sum() / len(key)
    )
    out["max_records_at_one_coordinate"] = int(counts.max())
    out["median_repeats_among_shared"] = float(np.median(counts[shared])) \
        if shared.any() else 0.0

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for kk, vv in out.items():
        print(f"{kk:42s} {vv}")


if __name__ == "__main__":
    main()
