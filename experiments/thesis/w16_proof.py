"""Numerical verification of Proposition 1 and its corollary.

Checks, for the independent-dilution model with an optional shared factor
theta ~ Gamma(k, 1/k):

  1. E|aV - U| = (2/pi) int (1 - Re phi_N(t)) / t^2 dt, the representation the
     proof of monotonicity uses.
  2. rho is strictly decreasing in mu and has at most one crossing of one.
  3. rho(mu) -> 2 as mu -> 0, and rho(mu) * sqrt(p*mu) -> sqrt(2/pi) * E[sqrt(theta)]
     as mu grows.
  4. the identity rho = E[a_{1+N}] / (1 - p) with a_n = E|Z_1 + ... + Z_n| / n.
"""
import os

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def charfun(t, p, lam, k=np.inf):
    """phi_N(t) = E_theta exp(lam*theta*(phi_Z(t) - 1))."""
    phiz = p * np.exp(1j * (1 - p) / p * t) + (1 - p) * np.exp(-1j * t)
    h = phiz - 1.0
    if not np.isfinite(k):
        return np.exp(lam * h)
    # E_theta exp(lam*theta*h) with theta ~ Gamma(k, 1/k): mgf = (1 - h*lam/k)^-k
    return (1.0 - lam * h / k) ** (-k)


def rho_integral(mu, p, k=np.inf, limit=4000.0):
    lam = mu / (1 - p)

    def integrand(t):
        return (1.0 - float(np.real(charfun(t, p, lam, k)))) / (t * t)

    val, _ = integrate.quad(integrand, 1e-12, limit, limit=4000)
    return 2.0 * val / (np.pi * mu)


def rho_series(mu, p, k=np.inf, nq=64):
    """Reference value through the Poisson closed form with a theta grid."""
    lam = mu / (1 - p)
    a = (1 - p) / p

    def e_abs(c, m):
        c = np.asarray(c, dtype=float)
        fl = np.floor(c)
        return (m - c) + 2.0 * (c * stats.poisson.cdf(fl, m) - m * stats.poisson.cdf(fl - 1.0, m))

    if not np.isfinite(k):
        thetas, wts = np.array([1.0]), np.array([1.0])
    else:
        q = (np.arange(nq) + 0.5) / nq
        thetas = stats.gamma.ppf(q, k, scale=1.0 / k)
        wts = np.full(nq, 1.0 / nq)
    tot = 0.0
    for th, wt in zip(thetas, wts):
        m1, m2 = p * lam * th, (1 - p) * lam * th
        v = np.arange(int(m1 + 12 * np.sqrt(m1) + 40) + 1)
        tot += wt * float((stats.poisson.pmf(v, m1) * e_abs(a * v, m2)).sum())
    return tot / mu


def a_n(p, n):
    """E|Z_1+...+Z_n| / n for Z = (1-p)/p w.p. p and -1 w.p. 1-p, by convolution."""
    a = (1 - p) / p
    pmf = np.array([1.0])
    for _ in range(n):
        new = np.zeros(len(pmf) + 1)
        new[:-1] += pmf * p
        new[1:] += pmf * (1 - p)
        pmf = new
    # entry j counts the -1 draws, so the sum is (n - j) * a - j
    j = np.arange(n + 1)
    vals = (n - j) * a - j
    return float((pmf * np.abs(vals)).sum() / n)



def check_a_n(nmax=10000):
    """Check a_{n+1} <= a_n (equality allowed) and the closed form of a_1 - a_2.

    Uses a_n = 2(1-p) P(Bin(n-1, p) = floor(n p)), which follows from
    S_n = B/p - n with B ~ Bin(n, p).
    """
    rows = []
    for p in (0.2, 0.5, 0.69, 0.9):
        n = np.arange(1, nmax + 1)
        a = 2.0 * (1.0 - p) * stats.binom.pmf(np.floor(n * p), n - 1, p)
        d = np.diff(a)
        closed = 2.0 * (1.0 - p) * min(p, 1.0 - p)
        rows.append(dict(p=p, n_checked=int(nmax),
                         max_increase=float(d.max()),
                         n_ties=int(np.sum(np.abs(d) <= 1e-12)),
                         a1=float(a[0]), a2=float(a[1]),
                         a1_minus_a2=float(a[0] - a[1]),
                         closed_form=float(closed)))
    out = pd.DataFrame(rows)
    out.to_csv(f"{HERE}/an_check.csv", index=False)
    print("\n(5) a_{n+1} <= a_n with equality allowed, and a_1 - a_2")
    print(out.round(6).to_string(index=False))
    return out


def main():
    rows = []

    # (1) the two evaluations agree
    for p in (0.3, 0.69, 0.9):
        for mu in (0.5, 1.0, 3.0):
            rows.append(dict(check="representation", p=p, mu=mu, k=np.inf,
                             integral=rho_integral(mu, p), series=rho_series(mu, p)))

    # (2) monotone in mu, and one crossing
    for p in (0.3, 0.5, 0.69, 0.9):
        for k in (np.inf, 2.0, 1.0):
            mus = np.exp(np.linspace(np.log(0.02), np.log(20.0), 60))
            vals = np.array([rho_series(m, p, k) for m in mus])
            diffs = np.diff(vals)
            rows.append(dict(check="monotone", p=p, mu=np.nan, k=k,
                             max_increase=float(diffs.max()),
                             crossings=int(np.sum(np.diff(np.sign(vals - 1.0)) != 0))))

    # (3) limits
    for p in (0.69, 0.9):
        for k in (np.inf, 2.0, 1.0):
            if np.isfinite(k):
                esq = float(np.exp(special.gammaln(k + 0.5) - special.gammaln(k)) / np.sqrt(k))
            else:
                esq = 1.0
            small = rho_series(0.01, p, k)
            big = 400.0 if not np.isfinite(k) else 4000.0
            large = rho_series(big, p, k)
            rows.append(dict(check="limit", p=p, mu=np.nan, k=k,
                             rho_at_zero=small, rho_sqrt_at_large=large * np.sqrt(p * big)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{HERE}/proof_check.csv", index=False)

    print("(1) representation vs series")
    print(df[df.check == "representation"].round(6).to_string(index=False))
    print("\n(2) monotonicity (max_increase must be <= 0) and crossings (must be <= 1)")
    print(df[df.check == "monotone"].round(6).to_string(index=False))
    print("\n(3) limit at mu -> 0 (should be 2) and rho*sqrt(p mu) at large mu")
    print("    expected: sqrt(2/pi) = %.4f times E[sqrt(theta)]" % np.sqrt(2 / np.pi))
    print(df[df.check == "limit"].round(4).to_string(index=False))

    # (4) the a_n identity
    print("\n(4) rho = E[a_{1+N}]/(1-p)")
    for p in (0.69,):
        for mu in (0.5, 2.0, 8.0):
            lam = mu / (1.0 - p)
            nmax = int(lam + 12 * np.sqrt(lam)) + 30
            n = np.arange(0, nmax + 1)
            pmf = stats.poisson.pmf(n, lam)
            an = np.array([a_n(p, i + 1) for i in n])
            ident = float((pmf * an).sum() / (1 - p))
            print(f"  p={p} mu={mu:<5} identity={ident:.6f} rho={rho_series(mu, p):.6f}")

    check_a_n()


if __name__ == "__main__":
    main()
