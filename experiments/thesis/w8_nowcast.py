"""E1: a mature delay-model nowcast against the loss-matched estimator.

Three things are compared on the same evaluation windows and the same loss:

  raw                 the visible count
  divide (empirical)  the completion share estimated by shrinkage from history
  mean (NB)           the conditional mean of the unreported mass
  median (NB)         the conditional median of the unreported mass
  factor (recent)     a multiplicative factor estimated on the 90 mature days
                      before the window, the usual nowcasting correction

Every estimator is scored on four losses: mean absolute error, root mean squared
error, total bias and the continuous ranked probability score of the implied
predictive distribution (exact, by summing over integer thresholds).

Outputs
    data/nowcast_compare.csv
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
RECENT = 90


def mom_kappa(p_raw, n):
    ok = np.isfinite(p_raw) & (n > 0)
    if ok.sum() < 5:
        return 0.0
    p = np.clip(p_raw[ok], 0.0, 1.0)
    nn = n[ok].astype(float)
    w = nn / nn.sum()
    pbar = float((w * p).sum())
    tau2 = max(float((w * (p - pbar) ** 2).sum()) - float((p * (1 - p)).sum() / nn.sum()), 0.0)
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1 - pbar) / tau2 - 1.0, 0.0))


def shrink(p_raw, n, p_parent, kappa, p_city):
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_parent)
    if not np.isfinite(kappa):
        return np.full_like(p_raw, p_parent)
    return (n * p_raw + kappa * p_parent + p_city) / (n + kappa + 1.0)


def crps(nb_params, V, Y, maxj, mask=None):
    """Exact CRPS for the discrete predictive Y = V + NB(mu, phi) or Poisson.

    The sum over integer thresholds is exact but linear in the largest count, so
    the caller passes a mask (a random subset of unit-days) and a capped maxj.
    """
    if mask is not None:
        V, Y = V[mask], Y[mask]
        nb_params = {"mu": nb_params["mu"][mask], "phi": nb_params["phi"]}
    total = np.zeros(V.shape, dtype=float)
    for j in range(int(maxj) + 1):
        ind = (Y <= j).astype(float)
        if nb_params["phi"] > 1.0 + 1e-9:
            n = np.maximum(nb_params["mu"] / (nb_params["phi"] - 1.0), 1e-9)
            pr = np.clip(n / (n + nb_params["mu"]), 1e-12, 1 - 1e-12)
            cdf = nbinom.cdf(np.maximum(j - V, 0), n, pr)
        else:
            cdf = poisson.cdf(np.maximum(j - V, 0), nb_params["mu"])
        F = np.where(j >= V, cdf, 0.0)
        total += (F - ind) ** 2
    return total


def one_window(df, day0, a, b, rows):
    all_days = int(df["day"].max()) + 1
    ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
    ed = ed[(ed >= 0) & (ed < all_days)]
    hd = np.setdiff1d(np.arange(all_days), ed)
    hd_recent = hd[hd >= (ed.min() - RECENT)][-RECENT:]
    tag = a[:7]

    for unit, label in (("pct_s", "precinct"), ("cell", "grid")):
        uniq = pd.Index(sorted(df[unit].unique()))
        codes = pd.Categorical(df[unit], categories=uniq).codes
        Y = np.zeros((len(uniq), all_days, K_MAX + 1), dtype=np.int16)
        np.add.at(Y, (codes, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
        F = Y.sum(axis=2)
        lam = F[:, hd].mean(axis=1).astype(float)
        lam_rec = F[:, hd_recent].mean(axis=1).astype(float)

        for k in LAGS:
            Vh = Y[:, hd, : k + 1].sum(axis=2).sum(axis=1).astype(float)
            Nh = F[:, hd].sum(axis=1).astype(float)
            Ve_r = Y[:, hd_recent, : k + 1].sum(axis=2).sum(axis=1).astype(float)
            Ne_r = F[:, hd_recent].sum(axis=1).astype(float)
            p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
            p_unit = shrink(p_raw, Nh, p_city, mom_kappa(p_raw, Nh), p_city)
            # recent 90-day factor, the usual nowcasting correction
            f_raw = np.divide(Ne_r, np.maximum(Ve_r, 1e-9))
            f_med = float(np.median(f_raw[np.isfinite(f_raw) & (Ne_r > 0)]))
            f_unit = np.clip(np.divide(Ne_r, np.maximum(Ve_r, 1.0), out=np.full_like(Ve_r, 1.0),
                                       where=Ve_r > 0), 1.0, 4.0)

            Ve = Y[:, ed, : k + 1].sum(axis=2).astype(float)
            Fe = F[:, ed].astype(float)
            mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
            Vh2 = Y[:, hd, : k + 1].sum(axis=2).astype(float)
            Fh2 = F[:, hd].astype(float)
            phi = float((((Fh2 - Vh2) - mu[:, None]) ** 2).mean() / max(mu.mean(), 1e-6))
            mu2 = mu[:, None] * np.ones_like(Fe)

            preds = {
                "raw": Ve,
                "divide_empirical": Ve / np.maximum(p_unit, 1e-3)[:, None],
                "mean_nb": Ve + mu2,
                "median_nb": Ve + poisson.ppf(0.5, mu2),
                "factor_recent_global": Ve * f_med,
                "factor_recent_unit": Ve * f_unit[:, None],
            }
            if phi > 1.0 + 1e-9:
                n = np.maximum(mu2 / (phi - 1.0), 1e-9)
                pr = np.clip(n / (n + mu2), 1e-12, 1 - 1e-12)
                preds["median_nb"] = Ve + nbinom.ppf(0.5, n, pr)

            rng = np.random.default_rng(20261206)
            mask = rng.random(Fe.shape) < 0.2
            maxj = min(300, int(np.percentile(Fe[mask], 99.9)) + 20)
            for name, P in preds.items():
                err = P - Fe
                row = dict(res=label, window=tag, lag=k, est=name,
                           mae=float(np.abs(err).mean()),
                           rmse=float(np.sqrt((err ** 2).mean())),
                           bias=float(err.mean()),
                           mu=float(mu.mean()), p=float(p_city), phi=phi)
                if name in ("mean_nb", "median_nb"):
                    c = crps({"mu": mu2, "phi": phi}, Ve, Fe, maxj, mask)
                    row["crps"] = float(c.mean())
                else:
                    # a point forecast has CRPS equal to its absolute error,
                    # evaluated here on the same subset used for the
                    # distributional scores so the two are comparable
                    row["crps"] = float(np.abs(err)[mask].mean())
                rows.append(row)
        del Y, F
    return None


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))
    # same record set as the main tables: records without a precinct code
    # are dropped instead of forming an all-zero residual unit
    df = df[df["pct"].notna()].copy()
    df["pct_s"] = df["pct"].fillna(-1).astype(int).astype(str)

    rows = []
    for a, b in WINDOWS:
        print("window", a, b, flush=True)
        one_window(df, day0, a, b, rows)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "nowcast_compare.csv"), index=False)
    for res in ("precinct", "grid"):
        t = out[(out.res == res) & (out.window == "2023-12")]
        if len(t):
            print(f"\n== {res} (window 2023-12)")
            print(t.pivot_table(index="est", columns="lag",
                                values=["mae", "rmse", "bias"]).round(4).to_string())


if __name__ == "__main__":
    main()
