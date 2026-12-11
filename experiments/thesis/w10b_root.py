"""Exact crossing of the division risk ratio, closed form.

rho(mu, p, k) = E|a*V - U| / mu,  a = (1-p)/p,  mu = (1-p)*lam,
V ~ Pois(p*theta*lam), U ~ Pois((1-p)*theta*lam), theta ~ Gamma(k, 1/k).

Conditional on theta, E|a v - U| has a closed form in Poisson CDFs:
    E|X - c| = (m - c) + 2 [ c F(floor c) - m F(floor c - 1) ],  X ~ Pois(m).
That removes the double sum and makes a converged root cheap.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def e_abs_pois(c, m):
    """E|X - c| for X ~ Pois(m), vectorised over c."""
    c = np.asarray(c, dtype=float)
    k = np.floor(c)
    f_k = stats.poisson.cdf(k, m)
    f_km1 = stats.poisson.cdf(k - 1.0, m)
    return (m - c) + 2.0 * (c * f_k - m * f_km1)


def expected_abs(a, m1, m2, k=np.inf, nq=64):
    """E|a*V - U| with theta shared by V and U."""
    if not np.isfinite(k):
        thetas, wts = np.array([1.0]), np.array([1.0])
    else:
        q = (np.arange(nq) + 0.5) / nq
        thetas = stats.gamma.ppf(q, k, scale=1.0 / k)
        wts = np.full(nq, 1.0 / nq)
    tot = 0.0
    for th, wt in zip(thetas, wts):
        m1t, m2t = m1 * th, m2 * th
        v = np.arange(int(m1t + 12 * np.sqrt(m1t) + 30) + 1)
        pv = stats.poisson.pmf(v, m1t)
        tot += wt * float((pv * e_abs_pois(a * v, m2t)).sum())
    return tot


def rho(mu, p, k=np.inf):
    lam = mu / (1 - p)
    a = (1 - p) / p
    return expected_abs(a, p * lam, (1 - p) * lam, k) / mu


def crossing(p, k=np.inf, lo=1e-3, hi=50.0):
    if rho(lo, p, k) - 1 < 0 or rho(hi, p, k) - 1 > 0:
        return np.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if rho(mid, p, k) - 1 > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    rows = []
    for p in (0.3, 0.5, 0.69, 0.693, 0.9):
        for k in (np.inf, 5, 2, 1, 0.6):
            x = crossing(p, k)
            rows.append(dict(p=p, k=k, crossing=x, approx=0.64 / p))
            print(f"p={p:<6} k={str(k):<5} root={x:.4f}  0.64/p={0.64/p:.4f}")
    pd.DataFrame(rows).to_csv(f"{HERE}/phase_root.csv", index=False)

    print("\nrho near the crossing, p=0.693:")
    for mu in (0.5, 0.7, 0.8, 0.85, 0.88, 0.9, 0.95, 1.0):
        print(f"  mu={mu:.2f}  rho={rho(mu, 0.693):.4f}")

    print("\nlimits, p=0.693:")
    for mu in (0.01, 0.05, 0.2, 5.0, 50.0):
        print(f"  mu={mu:<6} rho={rho(mu, 0.693):.4f}   rho*sqrt(p*mu)={rho(mu,0.693)*np.sqrt(0.693*mu):.3f}")


if __name__ == "__main__":
    main()
