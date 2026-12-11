"""Does the current visible count carry information about the unreported mass?

The main estimators use only the unit's historical rate and completion share.
This script adds the Gamma-Poisson conditional estimator of the reviewer's
comment 5: with lambda_u ~ Gamma(a, b) across unit-days and Poisson thinning,

    E[U | V] = (1 - p) (a + V) / (b + p),

which uses the visible count of the day being corrected.  The two limits are
tested against the V-free estimators on both supports.

  history moments  m = E[V], v = Var(V)  ->  a/b = m/p,  a/b^2 = (v - m)/p^2

Output: data/gp_compare.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
CELL, K_MAX = 0.01, 30
LAGS = (0, 7)
WINDOWS = [("2022-12-01", "2023-11-30"),
           ("2023-12-01", "2024-11-30"),
           ("2024-12-01", "2025-11-30")]


def mom_kappa(p_raw, n):
    ok = np.isfinite(p_raw) & (n > 0)
    if ok.sum() < 5:
        return 0.0
    p = np.clip(p_raw[ok], 0.0, 1.0)
    nn = n[ok].astype(float)
    w = nn / nn.sum()
    pbar = float((w * p).sum())
    tau2 = max(float((w * (p - pbar) ** 2).sum()) - float((p * (1.0 - p)).sum() / nn.sum()), 0.0)
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1.0 - pbar) / tau2 - 1.0, 0.0))


def shrink(p_raw, n, p_parent, kappa, p_city):
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_parent)
    if not np.isfinite(kappa):
        return np.full_like(p_raw, p_parent)
    return (n * p_raw + kappa * p_parent + p_city) / (n + kappa + 1.0)


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, n, pr), 0.0)
    return out


def gamma_fit(V, p):
    """method of moments for lambda_u ~ Gamma(a, b) from pooled unit-days"""
    m = float(V.mean())
    v = float(V.var(ddof=1))
    if not np.isfinite(v) or v <= m or m <= 0:
        return None
    b = m * p / (v - m)
    a = (m / p) * b
    return max(a, 1e-3), max(b, 1e-6)


def one_window(df, day0, a, b, rows):
    all_days = int(df["day"].max()) + 1
    ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
    ed = ed[(ed >= 0) & (ed < all_days)]
    hd = np.setdiff1d(np.arange(all_days), ed)
    tag = a[:7]

    for unit, label in (("pct_s", "precinct"), ("cell", "grid")):
        uniq = pd.Index(sorted(df[unit].unique()))
        codes = pd.Categorical(df[unit], categories=uniq).codes
        Y = np.zeros((len(uniq), all_days, K_MAX + 1), dtype=np.int16)
        np.add.at(Y, (codes, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
        F = Y.sum(axis=2)
        lam = F[:, hd].mean(axis=1).astype(float)

        for k in LAGS:
            Vh = Y[:, hd, : k + 1].sum(axis=2).sum(axis=1).astype(float)
            Nh = F[:, hd].sum(axis=1).astype(float)
            p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
            p_unit = shrink(p_raw, Nh, np.full(len(Vh), p_city),
                            mom_kappa(p_raw, Nh), p_city)

            Ve = Y[:, ed, : k + 1].sum(axis=2).astype(float)
            Fe = F[:, ed].astype(float)
            mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
            Vh2 = Y[:, hd, : k + 1].sum(axis=2).astype(float)
            Fh2 = F[:, hd].astype(float)
            phi = float((((Fh2 - Vh2) - mu[:, None]) ** 2).mean() / max(mu.mean(), 1e-6))

            # unit-scaled version: lambda_ud = lambda_u * theta, theta ~ Gamma(k, k),
            # so that the gamma layer carries only day-to-day variation and the
            # between-unit differences stay in the known mature mean
            mv, vv = float(Vh2.mean()), float(Vh2.var(ddof=1))
            kk = (mv * mv / (vv - mv)) if vv > mv > 0 else None

            fit = gamma_fit(Vh2.ravel(), float(p_unit.mean()))
            preds = {"raw": Ve,
                     "division": Ve / np.maximum(p_unit, 1e-3)[:, None],
                     "model at its mean": Ve + mu[:, None],
                     "model at its median": Ve + nb_median(mu, phi)[:, None]}
            if fit is not None:
                aa, bb = fit
                pp = float(np.clip(p_unit.mean(), 1e-3, 1 - 1e-3))
                preds["gamma-poisson mean"] = Ve + (1 - pp) * (aa + Ve) / (bb + pp)
                n = np.maximum(aa + Ve, 1e-6)
                pr = np.clip((bb + pp) / (bb + pp + (1 - pp)), 1e-9, 1 - 1e-9)
                preds["gamma-poisson median"] = Ve + nbinom.ppf(0.5, n, pr)
                rows.append(dict(res=label, window=tag, lag=k, est="__fit__",
                                 mae=aa, rmse=bb, bias=0.0, n=0))
            if kk is not None:
                pp = float(np.clip(p_unit.mean(), 1e-3, 1 - 1e-3))
                lu = np.maximum(lam, 1e-6)[:, None]
                preds["gamma-poisson mean (unit-scaled)"] = (
                    Ve + (1 - pp) * lu * (kk + Ve) / (kk + pp * lu))
                r = kk / lu + pp
                preds["gamma-poisson median (unit-scaled)"] = (
                    Ve + nbinom.ppf(0.5, kk + Ve, np.clip(r / (r + 1 - pp), 1e-9, 1 - 1e-9)))
                rows.append(dict(res=label, window=tag, lag=k, est="__k__",
                                 mae=kk, rmse=0.0, bias=0.0, n=0))

            for name, P in preds.items():
                e = P - Fe
                rows.append(dict(res=label, window=tag, lag=k, est=name,
                                 mae=float(np.abs(e).mean()),
                                 rmse=float(np.sqrt((e ** 2).mean())),
                                 bias=float(e.mean()), n=int(e.size)))
        del Y, F


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon", "boro_nm"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    df = df[df["pct"].notna()].copy()
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].astype(int).astype(str)

    rows = []
    for a, b in WINDOWS:
        print(f"window {a}..{b}")
        one_window(df, day0, a, b, rows)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "gp_compare.csv"), index=False)
    print("\nunit-scaled k:", d[d.est == "__k__"][["res", "window", "lag", "mae"]]
          .round(3).to_string(index=False))
    fits = d[d.est == "__fit__"]
    d = d[~d.est.isin(["__fit__", "__k__"])]
    print("\ngamma fits (a, b):")
    print(fits[["res", "window", "lag", "mae", "rmse"]].round(3).to_string(index=False))
    body = d[d.est != "__fit__"]
    for (res, win), g in body.groupby(["res", "window"]):
        t = g.pivot_table(index="lag", columns="est", values="mae")
        print(f"\n== {res} {win}\n{t.round(4).to_string()}")


if __name__ == "__main__":
    main()
