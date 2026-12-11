"""Theory against data: predicted and observed risk ratio of the division.

For every support we have an estimated unreported mass mu, a completion share p
and a dispersion phi = Var(U)/mu.  Under the day-level gamma model of
w10_phase.py the implied mixing strength is

    phi = 1 + mu / k        ->   k = mu / (phi - 1)

and the predicted risk ratio rho = E|(1-p)/p V - U| / mu can be computed
cell by cell.  This script lines the prediction up with the observed ratio
MAE(division) / MAE(raw) for the five ladder supports, the two New York
supports in three windows, and the two Los Angeles supports.

Output: data/theory_vs_data.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from scipy.stats import poisson

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SECOND = os.path.join(HERE, "..", "second_city", "data")
NQ = 240


def expected_abs(a, m1, m2, scale):
    if not np.isfinite(scale):
        thetas = np.ones(1)
    else:
        q = (np.arange(NQ) + 0.5) / NQ
        thetas = gamma_dist.ppf(q, scale, scale=1.0 / scale)
    tmax = float(max(thetas.max(), 1.5))
    vmax = min(int(max(8.0, 4.0 * np.sqrt(m1 * tmax) + m1 * tmax)), 400)
    umax = min(int(max(8.0, 4.0 * np.sqrt(m2 * tmax) + m2 * tmax)), 400)
    v = np.arange(vmax + 1)
    u = np.arange(umax + 1)
    tot = 0.0
    for th in thetas:
        w = np.outer(poisson.pmf(v, m1 * th), poisson.pmf(u, m2 * th))
        tot += float((w * np.abs(a * v[:, None] - u[None, :])).sum())
    return tot / len(thetas)


def predict(mu, p, k):
    a = (1.0 - p) / p
    lam = mu / (1.0 - p)
    return expected_abs(a, p * lam, mu, k) / mu


def main():
    rows = []

    sc = pd.read_csv(os.path.join(DATA, "scale_curve.csv"))
    sc = sc[(sc.window == "2023-12") & (sc.lag == 0)]
    piv = sc.pivot_table(index=["size_m", "shift_m"], columns="est", values="mae")
    diag = sc.groupby(["size_m", "shift_m"])[["mu", "p", "phi"]].first()
    for (size, shift), r in piv.iterrows():
        if shift != 0:
            continue
        d = diag.loc[(size, shift)]
        rows.append(dict(source="ladder", res=f"{size} m", window="2023-12", lag=0,
                         mu=d.mu, p=d.p, phi=d.phi,
                         obs=float(r["division"] / r["raw"])))

    dsc = pd.read_csv(os.path.join(DATA, "descriptives.csv"))
    mm = pd.read_csv(os.path.join(DATA, "main_metrics.csv"))
    mm = mm[mm["subset"] == "all"]
    for (res, win, lag), g in mm.groupby(["res", "window", "lag"]):
        if lag not in (0, 7):
            continue
        t = g.set_index("est")["mae"]
        if not {"raw", "rate_unit"} <= set(t.index):
            continue
        d = dsc[(dsc["res"] == res) & (dsc["window"] == win) & (dsc["lag"] == lag)]
        if not len(d):
            continue
        d = d.iloc[0]
        rows.append(dict(source="new york", res=res, window=win, lag=int(lag),
                         mu=d.mu, p=d.p, phi=np.nan,
                         obs=float(t["rate_unit"] / t["raw"])))

    lasd = pd.read_csv(os.path.join(SECOND, "lasd_scale.csv"))
    lasd = lasd[lasd.est != "__diag__"]
    for (res, lag), g in lasd.groupby(["res", "lag"]):
        if lag not in (0, 7):
            continue
        t = g.set_index("est")["mae"]
        d = g.iloc[0]
        rows.append(dict(source="los angeles", res=res, window="2026", lag=int(lag),
                         mu=d.mu, p=d.p, phi=d.phi,
                         obs=float(t["division"] / t["raw"])))

    out = pd.DataFrame(rows)
    # phi for New York comes from the dispersion of the unreported mass, which the
    # scripts record only for the ladder and Los Angeles; recompute it from the
    # ratio Var(U)/mu printed in Table 3 of the manuscript
    phi_ny = {("precinct", 0): 1.44, ("precinct", 7): 1.11,
              ("grid", 0): 1.20, ("grid", 7): 1.31}
    out["phi"] = [phi_ny.get((r.res, r.lag), r.phi) if r.source == "new york" else r.phi
                  for r in out.itertuples()]
    out["k"] = np.where((out.phi > 1) & out.mu.notna(),
                        out.mu / (out.phi - 1.0).clip(lower=1e-6), np.inf)
    out["pred_indep"] = [predict(m, p, np.inf) for m, p in zip(out.mu, out.p)]
    out["pred_k"] = [predict(m, p, k) for m, p, k in zip(out.mu, out.p, out.k)]
    out["pred_indep"] = out["pred_indep"].astype(float)
    out["pred_k"] = out["pred_k"].astype(float)
    out.to_csv(os.path.join(DATA, "theory_vs_data.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out[["source", "res", "window", "lag", "mu", "p", "k", "obs",
               "pred_indep", "pred_k"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
