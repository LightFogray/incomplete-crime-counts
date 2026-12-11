"""A phase diagram for the division, with and without within-unit overdispersion.

Independent Poisson dilution (V ~ Pois(p*lam), U ~ Pois((1-p)*lam), independent)
gives E|V(1-p)/p - U| >= E[U] for every lam: the division can never help.
The data say otherwise at coarse supports, so the mechanism has to be a positive
association between V and U.  The minimal one is a day-level intensity factor

    theta ~ Gamma(k, k),  E[theta] = 1,  Var(theta) = 1/k
    V | theta ~ Poisson(p * lam * theta),   U | theta ~ Poisson((1-p) * lam * theta)

which is the model behind the Gamma-Poisson estimator; 1/k -> 0 is independent
dilution.  This script computes the risk ratio

    rho(lam, p, k) = E| (1-p)/p * V - U | / E[U],      E[U] = (1-p) * lam

on a grid and writes data/phase.csv.

Output: data/phase.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from scipy.stats import poisson

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
PS = (0.3, 0.5, 0.69, 0.9)
KS = (np.inf, 5.0, 2.0, 1.0, 0.6)
MUS = np.exp(np.linspace(np.log(0.02), np.log(20.0), 45))
NQ = 240


def expected_abs(a, m1, m2, scale):
    """E|a*V - U| for V~Pois(m1*theta), U~Pois(m2*theta), theta ~ Gamma(scale, scale).

    scale = inf means theta = 1 (independent dilution).  theta is integrated with a
    quantile grid, which is enough for a smooth integrand.
    """
    if not np.isfinite(scale):
        thetas = np.ones(1)
    else:
        q = (np.arange(NQ) + 0.5) / NQ
        thetas = gamma_dist.ppf(q, scale, scale=1.0 / scale)

    vmax = int(max(8.0, 4.0 * np.sqrt(m1 * max(thetas.max(), 1.5)) + m1 * max(thetas.max(), 1.5)))
    vmax = min(vmax, 400)
    v = np.arange(vmax + 1)
    umax = int(max(8.0, 4.0 * np.sqrt(m2 * max(thetas.max(), 1.5)) + m2 * max(thetas.max(), 1.5)))
    umax = min(umax, 400)
    u = np.arange(umax + 1)

    tot = 0.0
    for th in thetas:
        pv = poisson.pmf(v, m1 * th)
        pu = poisson.pmf(u, m2 * th)
        w = np.outer(pv, pu)
        tot += float((w * np.abs(a * v[:, None] - u[None, :])).sum())
    return tot / len(thetas)


def main():
    rows = []
    for p in PS:
        a = (1.0 - p) / p
        for k in KS:
            for mu in MUS:
                lam = mu / (1.0 - p)
                r = expected_abs(a, p * lam, (1.0 - p) * lam, k)
                rows.append(dict(p=p, k=k, lam=lam, mu=mu, rho=r / mu))
        print(f"p={p} done")
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "phase.csv"), index=False)
    for p in PS:
        g = d[d.p == p]
        t = g.pivot_table(index="mu", columns="k", values="rho")
        lo = t.min()
        print(f"\n== p={p}: min rho by k\n{lo.round(3).to_string()}")
        cross = {}
        for k, col in t.items():
            below = t.index[t[k] < 1.0]
            cross[k] = float(below.min()) if len(below) else np.nan
        print("first mu with rho<1:", {k: round(v, 2) if v == v else None for k, v in cross.items()})


if __name__ == "__main__":
    main()
