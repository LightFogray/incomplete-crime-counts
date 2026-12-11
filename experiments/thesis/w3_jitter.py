"""W3: does the grid-level result depend on exact coordinates?

New York coordinates are heavily snapped (Chicago's are, NYC's less so), and a
0.01 deg cell is about 1.1 km wide, so a perturbation of a few tens of metres
should not matter.  This checks that claim instead of assuming it: displace
every event by N(0, sigma) metres, rebuild the grid, and rerun the three
estimators at the four lags.

If the ordering (division worse than raw, discrete median better than raw)
survives sigma up to 100 m, the finding is a property of the scale, not of the
particular alignment between points and cell edges.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
CELL = 0.01
K_MAX = 30
LAGS = (0, 1, 3, 7)
SIGMAS = (0, 25, 50, 100)
WINDOW = ("2024-12-01", "2025-11-30")
SEED = 20261206


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, n, pr), 0.0)
    return out


def shrink(p_raw, n, p_parent, kappa, p_city):
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_parent)
    if not np.isfinite(kappa):
        return np.full_like(p_raw, p_parent)
    return (n * p_raw + kappa * p_parent + p_city) / (n + kappa + 1.0)


def mom_kappa(p_raw, n):
    ok = np.isfinite(p_raw) & (n > 0)
    if ok.sum() < 5:
        return 0.0
    p = np.clip(p_raw[ok], 0.0, 1.0)
    nn = n[ok].astype(float)
    w = nn / nn.sum()
    pbar = float((w * p).sum())
    tau2 = max(float((w * (p - pbar) ** 2).sum()) - float((p * (1 - p)).sum() / nn.sum()), 0.0)
    return float("inf") if tau2 <= 1e-12 else float(max(pbar * (1 - pbar) / tau2 - 1.0, 0.0))


def run(df, day0, eval_days, hist_days, sigma):
    rng = np.random.default_rng(SEED)
    # metres per degree on the WGS84 sphere at the mean latitude of the data;
    # the earlier 0.75 factor was 1% off the true cosine (0.758 at 40.7 N)
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * float(np.cos(np.deg2rad(df["lat"].mean())))
    lat = df["lat"].to_numpy() + rng.normal(0, sigma, len(df)) / m_per_deg_lat
    lon = df["lon"].to_numpy() + rng.normal(0, sigma, len(df)) / m_per_deg_lon
    cell = (np.floor(lat / CELL).astype(np.int64).astype(str) + "_" +
            np.floor(lon / CELL).astype(np.int64).astype(str))
    uniq = pd.Index(sorted(pd.unique(cell)))
    ci = pd.Categorical(cell, categories=uniq).codes
    D = int(df["day"].max()) + 1
    Y = np.zeros((len(uniq), D, K_MAX + 1), dtype=np.int16)
    np.add.at(Y, (ci, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    F = Y.sum(axis=2)
    lam = F[:, hist_days].mean(axis=1).astype(float)
    rows = []
    for k in LAGS:
        Vh = Y[:, hist_days, : k + 1].sum(axis=2).sum(axis=1).astype(float)
        Nh = F[:, hist_days].sum(axis=1).astype(float)
        p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
        p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
        p_unit = shrink(p_raw, Nh, np.full(len(Vh), p_city),
                        mom_kappa(p_raw, Nh), p_city)
        Ve = Y[:, eval_days, : k + 1].sum(axis=2).astype(float)
        Fe = F[:, eval_days].astype(float)
        mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3 * lam + 3)
        Vh2 = Y[:, hist_days, : k + 1].sum(axis=2).astype(float)
        Fh2 = F[:, hist_days].astype(float)
        phi = float((((Fh2 - Vh2) - mu[:, None]) ** 2).mean() / max(mu.mean(), 1e-6))
        preds = {"raw": Ve,
                 "rate_unit": Ve / np.maximum(p_unit, 1e-3)[:, None],
                 "nb_median": Ve + nb_median(mu, phi)[:, None]}
        for name, P in preds.items():
            rows.append(dict(sigma=sigma, lag=k, est=name,
                             mae=float(np.abs(P - Fe).mean()),
                             n_cells=int(len(uniq)), mu=float(mu.mean()),
                             frac_zero=float((Ve == 0).mean())))
    del Y, F
    return rows


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    D = int(df["day"].max()) + 1
    ev = np.array([(d - day0).days for d in pd.date_range(*WINDOW, freq="D")])
    ev = ev[(ev >= 0) & (ev < D)]
    hist = np.setdiff1d(np.arange(D), ev)
    rows = []
    for s in SIGMAS:
        r = run(df, day0, ev, hist, s)
        print(f"sigma={s:4d} done: raw lag0 MAE {[x for x in r if x['lag']==0 and x['est']=='raw'][0]['mae']:.4f}, "
              f"cells {r[0]['n_cells']}")
        rows += r
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "w3_jitter.csv"), index=False)
    piv = out.pivot_table(index=["sigma", "lag"], columns="est", values="mae").round(4)
    print(piv.to_string())
    json.dump(piv.reset_index().to_dict("records"),
              open(os.path.join(OUT, "w3_verdict.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
