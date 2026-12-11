"""Paired block bootstrap for the difference in MAE.

The manuscript reports point estimates of MAE for raw counts, the division, the
mean of the model and the median.  Those point estimates come from the same
unit-days, so the uncertainty that matters is the uncertainty of the *paired*
difference, not of either level.  Two dependence structures are resampled:

  time blocks   whole 7-day blocks of days (52 of them in a 365-day window),
                which keeps weekly cycles and serial correlation inside a block;
  two-way       time blocks and units resampled together, which also carries the
                spatial heterogeneity of the unit-level error.

Both resample unit-days, so the pairing between estimators is preserved by
construction: the same draw is used for raw, division, mean and median.

Run:  ../../.venv/Scripts/python.exe w12_boot.py
Out:  data/boot_ci.csv
"""

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
REPS = 4000
BLOCK = 7
RNG = np.random.default_rng(20261208)

PAIRS = [("median", "raw"), ("division", "raw"), ("median", "division"),
         ("mean", "raw"), ("mean", "median")]


def load(res):
    z = np.load(os.path.join(D, "boot_%s.npz" % res))
    return {"raw": z["raw"].astype(float), "median": z["med"].astype(float),
            "division": z["div"].astype(float), "mean": z["mean"].astype(float)}


def draw_time(ndays):
    nb = int(np.ceil(ndays / BLOCK))
    starts = RNG.integers(0, ndays, size=nb)
    return np.concatenate([(s + np.arange(BLOCK)) % ndays for s in starts])[:ndays]


def boot_time(err, reps=REPS):
    nd = err["raw"].shape[1]
    out = {f"{a}_{b}": np.empty(reps) for a, b in PAIRS}
    for r in range(reps):
        idx = draw_time(nd)
        for a, b in PAIRS:
            ea, eb = err[a][:, idx], err[b][:, idx]
            out[f"{a}_{b}"][r] = ea.mean() - eb.mean()
    return out


def boot_two_way(err, reps=REPS):
    nu, nd = err["raw"].shape
    out = {f"{a}_{b}": np.empty(reps) for a, b in PAIRS}
    for r in range(reps):
        di = draw_time(nd)
        ui = RNG.integers(0, nu, size=nu)
        for a, b in PAIRS:
            ea, eb = err[a][np.ix_(ui, di)], err[b][np.ix_(ui, di)]
            out[f"{a}_{b}"][r] = ea.mean() - eb.mean()
    return out


def main():
    rows = []
    for res in ("precinct", "grid"):
        err = load(res)
        base = {k: float(v.mean()) for k, v in err.items()}
        for scheme, fn in (("time blocks (7 d)", boot_time),
                           ("two-way (time x unit)", boot_two_way)):
            draws = fn(err)
            for a, b in PAIRS:
                d = draws[f"{a}_{b}"]
                lo, hi = np.percentile(d, [2.5, 97.5])
                point = base[a] - base[b]
                rel = 100.0 * point / base[b]
                rel_lo = 100.0 * lo / base[b]
                rel_hi = 100.0 * hi / base[b]
                rows.append(dict(support=res, scheme=scheme,
                                 contrast=f"{a} - {b}",
                                 delta=point, lo=lo, hi=hi,
                                 rel_pct=rel, rel_lo=rel_lo, rel_hi=rel_hi,
                                 crosses_zero=bool(lo < 0 < hi)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(D, "boot_ci.csv"), index=False)
    pd.set_option("display.width", 160)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
