"""Simulation check of the boundary in Section 4.3.

For a grid of final-count means lam and completion shares p, draw Y from a
negative-binomial (or Poisson) law, thin it binomially to get V, and compare the
absolute error of three predictors: the visible count, the division, and the
median of the unreported mass. Records where the median overtakes the raw count
are compared with the analytic boundary P(U=0)=1/2.
"""
import json, os
import numpy as np
from scipy.stats import nbinom, poisson

OUT = "data"
RNG = np.random.default_rng(20261206)
N = 40000

def draw(lam, phi, n):
    if phi <= 1.0 + 1e-9:
        return RNG.poisson(lam, n)
    var = phi * lam
    r = lam * lam / (var - lam)
    q = lam / (var - lam)
    return RNG.negative_binomial(r, q / (1.0 + q), n)

def mu_median(mu, phi):
    if phi <= 1.0 + 1e-9:
        return poisson.ppf(0.5, mu)
    var = phi * mu
    r = mu * mu / (var - mu)
    q = mu / (var - mu)
    return nbinom.ppf(0.5, r, q / (1.0 + q))

rows = []
for phi in (1.0, 1.2, 1.6):
    for p in (0.3, 0.5, 0.7, 0.9):
        for lam in np.exp(np.linspace(np.log(0.05), np.log(30.0), 40)):
            Y = draw(lam, phi, N)
            V = RNG.binomial(Y, p)
            U = Y - V
            mu = (1.0 - p) * lam
            med = V + mu_median(mu, phi)
            div = V / p
            rows.append(dict(phi=phi, p=p, lam=float(lam),
                             mu=float(mu), mean_V=float(V.mean()),
                             mae_raw=float(np.abs(V - Y).mean()),
                             mae_div=float(np.abs(div - Y).mean()),
                             mae_med=float(np.abs(med - Y).mean()),
                             p_u0=float((U == 0).mean()),
                             frac_zero=float((mu_median(mu, phi) == 0).mean())))
os.makedirs(OUT, exist_ok=True)
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "sim_boundary.csv"), index=False)
recs = []
for (phi, p), d in df.groupby(["phi", "p"]):
    d = d.sort_values("mu").reset_index(drop=True)
    better = d[d.mae_med < d.mae_raw]
    pred = np.log(2) if abs(phi - 1) < 1e-9 else (phi - 1) * np.log(2) / np.log(phi)
    recs.append(dict(phi=phi, p=p,
                     mu_cross=float(better.mu.iloc[0]) if len(better) else np.nan,
                     mu_div_worst=float(d.loc[d.mae_div.idxmax(), "mu"]),
                     pred_boundary=float(pred)))
cmp = pd.DataFrame(recs)
cmp.to_csv(os.path.join(OUT, "sim_boundary_summary.csv"))
print(cmp.round(3).to_string())
