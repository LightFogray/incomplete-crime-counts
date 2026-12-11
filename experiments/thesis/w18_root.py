"""Roots of rho(mu, p, k) = 1 and the direction of the mixture effect.

rho is computed from the size-biased identity validated here,

    rho = 1/(1-p) * E_{theta*} E_{N ~ Pois(lam theta*)}[ a_{N+1} ],
    a_n = E|Z_1 + ... + Z_n| / n,

which is the representation used in Appendix A. Two things are checked:

  1. the identity reproduces the direct double sum E|aV - U| / mu;
  2. the roots at p = 0.693 for k in {0.5, 1, 2, 5, inf} and the direction of
     d mu*/dk (the text claims a direction; this script decides it).

Writes data/root_k.csv and prints a table.
"""
import os

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def a_table(p, nmax):
    """A[n] = E|Z_1+...+Z_n|/n for n = 1..nmax, via a single binomial recursion."""
    a = (1.0 - p) / p
    A = np.zeros(nmax + 1)
    pmf = np.array([1.0])
    for n in range(1, nmax + 1):
        new = np.zeros(len(pmf) + 1)
        new[:-1] += pmf * p
        new[1:] += pmf * (1.0 - p)
        pmf = new
        j = np.arange(n + 1)
        A[n] = (pmf * np.abs((n - j) * a - j)).sum() / n
    return A


def rho_sizebiased(mu, p, k=np.inf, A=None, nq=48):
    lam = mu / (1.0 - p)
    nmax = int(lam * (1.0 if not np.isfinite(k) else 3.0) + 12.0 * np.sqrt(lam) + 60)
    if A is None or len(A) <= nmax:
        A = a_table(p, nmax + 1)
    if not np.isfinite(k):
        thetas, wts = np.array([1.0]), np.array([1.0])
    else:
        q = (np.arange(nq) + 0.5) / nq
        thetas = stats.gamma.ppf(q, k + 1.0, scale=1.0 / k)  # theta* ~ Gamma(k+1, k)
        wts = np.full(nq, 1.0 / nq)
    tot = 0.0
    for th, wt in zip(thetas, wts):
        m = lam * th
        hi = min(len(A) - 1, int(m + 12.0 * np.sqrt(m)) + 40)
        n = np.arange(0, hi)  # index n means a_{N+1} = A[N+1]
        pmf = stats.poisson.pmf(n, m)
        tot += wt * float((pmf * A[n + 1]).sum() / max(pmf.sum(), 1e-300))
    return tot / (1.0 - p)


def rho_double(mu, p):
    lam = mu / (1.0 - p)
    a = (1.0 - p) / p
    m1, m2 = p * lam, (1.0 - p) * lam
    v = np.arange(int(m1 + 12 * np.sqrt(m1) + 40) + 1)
    c = a * v
    fl = np.floor(c)
    e_abs = (m2 - c) + 2.0 * (c * stats.poisson.cdf(fl, m2) - m2 * stats.poisson.cdf(fl - 1.0, m2))
    return float((stats.poisson.pmf(v, m1) * e_abs).sum() / mu)


def main():
    p = 0.693
    A = a_table(p, 4000)
    rows = []
    for mu in (0.3, 0.886, 2.0, 6.0):
        rows.append(dict(kind="identity", k=np.inf, mu=mu,
                         size_biased=rho_sizebiased(mu, p, A=A), double_sum=rho_double(mu, p)))
    for k in (np.inf, 5.0, 2.0, 1.0, 0.5):
        root = optimize.brentq(lambda m: rho_sizebiased(m, p, k, A=A) - 1.0, 0.02, 20.0, xtol=1e-6)
        rows.append(dict(kind="root", k=k, mu=root, size_biased=np.nan, double_sum=np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "root_k.csv"), index=False)
    print(df.round(6).to_string(index=False))
    idn = df[df.kind == "identity"]
    print("\nmax |identity - double sum| = %.2e" % (idn.size_biased - idn.double_sum).abs().max())
    r = df[df.kind == "root"].sort_values("k")
    print("roots (k ascending):", np.round(r.mu.values, 4))
    print("mu* increases with k:", bool(np.all(np.diff(r.mu.values) > 0)))


if __name__ == "__main__":
    main()
