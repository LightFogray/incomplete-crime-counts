"""E2: does per-unit heterogeneity change the theoretical risk ratio?

Table 10 compares the measured ratio with rho evaluated at the support averages
(mu_bar, p_bar, k_bar). If mu and p vary across units, the aggregate risk is
not rho of the averages: under the model the expected absolute risks add, so the
right aggregate is the mu-weighted average of rho(mu_u, p_u, k_u).

This script recomputes, for the two New York supports and every lag, three
numbers per cell:

    observed        MAE(division) / MAE(raw), same units and days
    homogeneous     rho(mu_bar, p_bar, k_bar)
    weighted        sum(mu_u * rho(mu_u, p_u, k_u)) / sum(mu_u)

and, for lag 0, per-unit sign agreement between rho(mu_u, p_u, k_u) > 1 and the
unit's own measured damage.

Output data/hetero.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import gamma, poisson

import w_all as wa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
WIN = ("2023-12-01", "2024-11-30")
PHI = {("precinct", 0): 1.44, ("precinct", 1): 1.30, ("precinct", 3): 1.20,
       ("precinct", 7): 1.11, ("grid", 0): 1.20, ("grid", 1): 1.20,
       ("grid", 3): 1.24, ("grid", 7): 1.31}


def e_abs_pois(c, m):
    c = np.asarray(c, dtype=float)
    fl = np.floor(c)
    return (m - c) + 2.0 * (c * poisson.cdf(fl, m) - m * poisson.cdf(fl - 1.0, m))


def rho(mu, p, k):
    """rho for a single unit, or vectorised over units."""
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    p = np.atleast_1d(np.asarray(p, dtype=float))
    lam = mu / (1.0 - p)
    a = (1.0 - p) / p
    out = np.empty_like(mu)
    for i, (m, pp, ll, aa) in enumerate(zip(mu, p, lam, a)):
        kk = k if np.isscalar(k) else k[i]
        if (not np.isfinite(kk)) or kk <= 0.02:
            thetas, wts = np.array([1.0]), np.array([1.0])
        else:
            q = (np.arange(48) + 0.5) / 48
            thetas = gamma.ppf(q, kk, scale=1.0 / kk)
            wts = np.full(48, 1.0 / 48)
        tot = 0.0
        for th, wt in zip(thetas, wts):
            m1, m2 = pp * ll * th, (1 - pp) * ll * th
            v = np.arange(int(m1 + 12 * np.sqrt(m1) + 30) + 1)
            tot += wt * float((poisson.pmf(v, m1) * e_abs_pois(aa * v, m2)).sum())
        out[i] = tot / m
    return out


def main():
    df = pd.read_parquet(wa.SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= wa.K_MAX)]
    df = df[df["pct"].notna()].copy()
    df["cell"] = (np.floor(df["lat"] / wa.CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / wa.CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].astype(int).astype(str)

    all_days = int(df["day"].max()) + 1
    ed = np.array([(d - day0).days for d in pd.date_range(*WIN, freq="D")])
    ed = ed[(ed >= 0) & (ed < all_days)]
    hd = np.setdiff1d(np.arange(all_days), ed)

    rows, cells = [], []
    for unit, label in (("pct_s", "precinct"), ("cell", "grid")):
        uniq = pd.Index(sorted(df[unit].unique()))
        codes = pd.Categorical(df[unit], categories=uniq).codes
        Y = np.zeros((len(uniq), all_days, wa.K_MAX + 1), dtype=np.int16)
        np.add.at(Y, (codes, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
        F = Y.sum(axis=2)
        lam = F[:, hd].mean(axis=1).astype(float)

        parent = None
        if label == "grid":
            puniq = pd.Index(sorted(df["pct_s"].unique()))
            pc = pd.Categorical(df["pct_s"], categories=puniq).codes
            parent = (pd.Series(pc).groupby(codes).agg(lambda s: s.value_counts().index[0])
                      .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())

        for k in wa.LAGS:
            Vh = Y[:, hd, : k + 1].sum(axis=2).sum(axis=1).astype(float)
            Nh = F[:, hd].sum(axis=1).astype(float)
            p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
            p_par = np.full(len(Vh), p_city)
            if parent is not None:
                npar = int(parent.max()) + 1
                vp = np.bincount(parent, weights=Vh, minlength=npar)
                np_ = np.bincount(parent, weights=Nh, minlength=npar)
                pp = np.divide(vp, np_, out=np.full(npar, np.nan), where=np_ > 0)
                p_par = wa.shrink(pp, np_, p_city, wa.mom_kappa(pp, np_), p_city)[parent]
            p_unit = wa.shrink(p_raw, Nh, p_par, wa.mom_kappa(p_raw, Nh), p_city)
            mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)

            p_unit = np.where(np.isfinite(p_unit), p_unit, p_city)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            phi = PHI[(label, k)]
            kk = mu / max(phi - 1.0, 1e-6)
            r_unit = np.nan_to_num(rho(mu, p_unit, kk), nan=1.0, posinf=1.0, neginf=1.0)
            r_w = float((mu * r_unit).sum() / mu.sum())
            r_h = float(rho(mu.mean(), p_unit.mean(), mu.mean() / max(phi - 1.0, 1e-6))[0])

            Ve = Y[:, ed, : k + 1].sum(axis=2).astype(float)
            Fe = F[:, ed].astype(float)
            div = np.abs(Ve / np.maximum(p_unit, 1e-3)[:, None] - Fe).mean(axis=1)
            raw = np.abs(Ve - Fe).mean(axis=1)
            obs = float(div.mean() / raw.mean())

            rows.append(dict(res=label, lag=k, mu_bar=float(mu.mean()),
                             p_bar=float(p_unit.mean()), phi=phi,
                             observed=obs, homogeneous=r_h, weighted=r_w,
                             n_units=int(len(uniq))))
            if k == 0:
                ok = raw > 0
                damage = div > raw
                pred = r_unit > 1.0
                cells.append(dict(res=label,
                                  sign_agreement=float((damage[ok] == pred[ok]).mean()),
                                  n=int(ok.sum()),
                                  spearman=float(pd.Series(r_unit[ok]).corr(
                                      pd.Series((div / np.maximum(raw, 1e-9))[ok]),
                                      method="spearman"))))
            print(f"{label} lag={k} obs={obs:.3f} hom={r_h:.3f} w={r_w:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "hetero.csv"), index=False)
    pd.DataFrame(cells).to_csv(os.path.join(OUT, "hetero_cells.csv"), index=False)
    print(pd.DataFrame(cells).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
