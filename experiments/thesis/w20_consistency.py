"""w20_consistency.py -- cross-experiment invariant checks.

The 2026-12-09 review asked for one thing that the table-level checker cannot do:
proof that two experimental scripts which appear in the same manuscript use the
same estimator. Two checks are implemented here.

C1  Functional identity.  The negative-binomial median used by the New York
    ladder (w7_scale.nb_median) and by the second-agency ladder
    (experiments/second_city/l1_scale.nb_median) must return the same integer
    for the same (mu, phi). The two files are separate copies, which is exactly
    how the rounded-baseline script drifted: it used n = 1/phi and
    p = 1/(1 + phi*mu), a different negative-binomial family that coincides
    with the correct one only when mu is small.

C2  Aggregate identity.  The median column of Table 14 (integer-valued
    baselines, w17_round) and the median column of Table 7 (scale ladder,
    w7_scale) are produced by different scripts on the same window and cells.
    Their mean absolute errors must agree to rounding.

Output: data/consistency.csv, data/consistency.json
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SECOND = os.path.join(HERE, "..", "second_city")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def buggy_median(mu, phi):
    """The parametrisation used by w17_round before the 2026-12-09 fix."""
    mu = np.maximum(mu, 0.0)
    med = nbinom.ppf(0.5, 1.0 / phi, 1.0 / (1.0 + phi * np.maximum(mu, 0.0)))
    return np.where(np.isfinite(med), med, 0.0)


def main():
    w7 = load_module("w7", os.path.join(HERE, "w7_scale.py"))
    l1 = load_module("l1", os.path.join(SECOND, "l1_scale.py"))

    # ---- C1: functional identity on a grid that spans the manuscript's range
    mus = np.concatenate([np.array([0.0, 0.01, 0.05, 0.1]),
                          np.linspace(0.2, 12.0, 60)])
    phis = np.array([1.0, 1.05, 1.10, 1.20, 1.44, 1.60, 2.0])
    rows = []
    for phi in phis:
        a = w7.nb_median(mus, phi)
        b = l1.nb_median(mus, phi)
        c = buggy_median(mus, phi)
        rows.append({
            "phi": phi,
            "max_abs_diff_w7_vs_l1": float(np.max(np.abs(a - b))),
            "max_abs_diff_w7_vs_buggy": float(np.max(np.abs(a - c))),
            "max_rel_diff_w7_vs_buggy": float(np.max(np.abs(a - c) / np.maximum(a, 1))),
        })
    c1 = pd.DataFrame(rows)
    print("C1 negative-binomial median, w7 vs second-city vs the old formula")
    print(c1.round(4).to_string(index=False))

    # ---- C2: aggregate identity of the two tables' median columns
    rc = pd.read_csv(os.path.join(DATA, "round_curve.csv"))
    sc = pd.read_csv(os.path.join(DATA, "scale_curve.csv"))
    win = sorted(rc["window"].unique())[1] if len(rc["window"].unique()) > 1 else rc["window"].unique()[0]
    win_sc = sorted(sc["window"].unique())[1] if len(sc["window"].unique()) > 1 else sc["window"].unique()[0]
    win = rc["window"].unique()[0] if win not in sc["window"].unique() else win
    win_sc = win
    rows = []
    for size in sorted(rc["size_m"].unique()):
        a = rc[(rc["size_m"] == size) & (rc["window"] == win) &
               (rc["shift_m"] == 0) & (rc["est"] == "median")]
        b = sc[(sc["size_m"] == size) & (sc["window"] == win_sc) &
               (sc["shift_m"] == 0) & (sc["lag"] == 0) & (sc["est"] == "median")]
        if len(a) == 0 or len(b) == 0:
            continue
        rows.append({
            "size_m": size,
            "median_mae_table14": float(a["mae"].iloc[0]),
            "median_mae_table7": float(b["mae"].iloc[0]),
            "abs_diff": float(abs(a["mae"].iloc[0] - b["mae"].iloc[0])),
            "mu": float(a["mu"].iloc[0]),
            "phi": float(a["phi"].iloc[0]),
            "units": int(a["units"].iloc[0]),
        })
    c2 = pd.DataFrame(rows)
    print("\nC2 median column of Table 14 against Table 7, same cells")
    print(c2.round(4).to_string(index=False))

    c1.to_csv(os.path.join(DATA, "consistency.csv"), index=False)
    verdict = {
        "c1_max_diff_w7_vs_l1": float(c1["max_abs_diff_w7_vs_l1"].max()),
        "c1_max_diff_w7_vs_buggy": float(c1["max_abs_diff_w7_vs_buggy"].max()),
        "c2_max_abs_mae_gap": float(c2["abs_diff"].max()) if len(c2) else None,
        "c2_tolerance": 0.01,
        "c2_pass": bool(len(c2) > 0 and c2["abs_diff"].max() <= 0.01),
    }
    with open(os.path.join(DATA, "consistency.json"), "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print("\n" + json.dumps(verdict, indent=2, ensure_ascii=False))
    if not verdict["c2_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
