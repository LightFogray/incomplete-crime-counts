"""Check the Gil-Pelaez integral of w16_proof.py for the cosine (imaginary) term.

The characteristic function of the two-point increment Z is complex,

    phi_Z(t) = p exp(i t (1-p)/p) + (1-p) exp(-i t),

so the risk ratio must use the full real part

    Re phi_N(t) = E_theta[ exp(-lam theta h(t)) cos(lam theta g(t)) ],
    h = 1 - Re phi_Z,  g = Im phi_Z.

w16_proof.charfun returns exp(lam (phi_Z - 1)) as a complex number and
rho_integral takes np.real() of it, so the cosine term is present. This script
verifies that claim three ways:

  (a) the integral against the Poisson double sum at the reported root
      (p = 0.693, mu = 0.886, where rho should be 1),
  (b) the same integral with the cosine deliberately dropped, which must
      reproduce the 0.97438 quoted in review,
  (c) a grid of (p, mu) pairs, integral vs double sum.

Writes data/coscheck.csv and prints a verdict line.
"""
import os

import numpy as np
import pandas as pd
from scipy import integrate, stats

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def phiz(t, p):
    return p * np.exp(1j * (1.0 - p) / p * t) + (1.0 - p) * np.exp(-1j * t)


def rho_gil(mu, p, drop_cos=False, limit=4000.0):
    """2/(pi mu) int (1 - Re phi_N(t)) / t^2 dt; lam = mu/(1-p)."""
    lam = mu / (1.0 - p)

    def integrand(t):
        z = phiz(t, p)
        h = 1.0 - np.real(z)
        g = np.imag(z)
        if drop_cos:
            # the erroneous variant: treat phi_Z as real and ignore Im phi_Z
            re_phi = np.exp(-lam * h)
        else:
            re_phi = np.exp(-lam * h) * np.cos(lam * g)
        return (1.0 - re_phi) / (t * t)

    val, _ = integrate.quad(integrand, 1e-12, limit, limit=4000)
    return 2.0 * val / (np.pi * mu)


def rho_series(mu, p, nmax_pad=12.0):
    """Direct double sum: E|aV - U|/mu with V ~ Pois(p lam), U ~ Pois((1-p) lam)."""
    lam = mu / (1.0 - p)
    a = (1.0 - p) / p
    m1, m2 = p * lam, (1.0 - p) * lam
    v = np.arange(int(m1 + nmax_pad * np.sqrt(m1) + 40) + 1)
    c = a * v

    def e_abs(u, m):
        fl = np.floor(u)
        # E|u - U| for U ~ Pois(m)
        return (m - u) + 2.0 * (u * stats.poisson.cdf(fl, m) - m * stats.poisson.cdf(fl - 1.0, m))

    return float((stats.poisson.pmf(v, m1) * e_abs(c, m2)).sum() / mu)


def main():
    rows = []
    p0, mu0 = 0.693, 0.886
    rows.append(dict(check="at_root", p=p0, mu=mu0, lam=mu0 / (1 - p0),
                     gil_full=rho_gil(mu0, p0),
                     gil_no_cos=rho_gil(mu0, p0, drop_cos=True),
                     double_sum=rho_series(mu0, p0)))

    for p in (0.3, 0.5, 0.693, 0.9):
        for mu in (0.1, 0.4, 0.886, 2.0, 8.0):
            rows.append(dict(check="grid", p=p, mu=mu, lam=mu / (1 - p),
                             gil_full=rho_gil(mu, p),
                             gil_no_cos=rho_gil(mu, p, drop_cos=True),
                             double_sum=rho_series(mu, p)))

    df = pd.DataFrame(rows)
    df["err_full"] = df.gil_full - df.double_sum
    df["err_no_cos"] = df.gil_no_cos - df.double_sum
    df.to_csv(os.path.join(HERE, "coscheck.csv"), index=False)

    pd.set_option("display.width", 200)
    print(df.round(6).to_string(index=False))
    print()
    print("max |integral_full - double_sum| = %.2e" % df.err_full.abs().max())
    print("max |integral_no_cosine - double_sum| = %.2e" % df.err_no_cos.abs().max())
    print("at the reported root: full %.5f, no-cosine %.5f, double sum %.5f"
          % (rows[0]["gil_full"], rows[0]["gil_no_cos"], rows[0]["double_sum"]))
    ok = df.err_full.abs().max() < 0.02 * df.err_no_cos.abs().max()
    verdict = ("code INCLUDES the cosine term (max error %.1e, integration truncated at %.0f)"
               % (df.err_full.abs().max(), 4000.0)) if ok else "code MISSING cosine"
    print(verdict)


if __name__ == "__main__":
    main()
