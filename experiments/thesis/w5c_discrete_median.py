"""W5c: the discrete-median correction.

Rate scaling predicts  v / p  (mean-optimal).  At fine resolution most units
have v in {0, 1} and the scaling inflates cells that were already complete,
which MAE punishes.  W5b showed a global conditional median is better at lag 0
but worse at longer lags, because it ignores how busy the unit is.

Proposed estimator: the unreported mass  U = F - V  has mean

    mu_c = (1/p_c - 1) * lambda_c        (lambda_c = unit's mature daily rate)

and, treating U as (approximately) Poisson, the *median* of U is

    q50(mu) ~= floor(mu + 1/3 - 0.02/max(mu, 1e-9))   for mu >= 0

so the MAE-optimal point prediction is  v + q50(mu).  Because q50(mu) = 0 for
mu < 0.5, the estimator is the identity on sparse cells and only inflates units
where the expected unreported mass is large.  That is the mechanism the scale
crossover needs.

Frozen criterion: beat the raw count at BOTH resolutions and all four lags.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
CELL = 0.01
K_MAX = 30
EVAL_START = pd.Timestamp("2023-11-28")
EVAL_END = pd.Timestamp("2024-11-26")
LAGS = (0, 1, 3, 7)


def nb_median(mu, phi):
    """Median of a negative-binomial with mean mu and variance phi*mu.
    phi <= 1 falls back to the Poisson median."""
    from scipy.stats import nbinom, poisson
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = mu / (phi - 1.0)
        pr = np.where(n > 0, np.maximum(n, 1e-6) / (np.maximum(n, 1e-6) + mu), 1.0)
        nb = nbinom.ppf(0.5, np.maximum(n, 1e-6), np.clip(pr, 1e-9, 1 - 1e-9))
        out = np.where(mu > 0, nb, 0.0)
    return out


def poisson_median(mu):
    """Exact Poisson median (scipy ppf at 0.5), vectorised."""
    from scipy.stats import poisson
    return poisson.ppf(0.5, np.maximum(mu, 0.0))


def mom_kappa(p_raw, n):
    ok = np.isfinite(p_raw) & (n > 0)
    if ok.sum() < 5:
        return 0.0
    p = np.clip(p_raw[ok], 0.0, 1.0)
    nn = n[ok].astype(float)
    w = nn / nn.sum()
    pbar = float((w * p).sum())
    var_obs = float((w * (p - pbar) ** 2).sum())
    var_bin = float((p * (1.0 - p)).sum() / nn.sum())
    tau2 = max(var_obs - var_bin, 0.0)
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1.0 - pbar) / tau2 - 1.0, 0.0))


def shrink(p_raw, n, p_parent, kappa, p_city):
    """EB shrink with one pseudo-observation at the city rate, so no unit can
    end up with p = 0 (which would explode 1/p)."""
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_parent)
    if not np.isfinite(kappa):
        return np.full_like(p_raw, p_parent)
    return (n * p_raw + kappa * p_parent + p_city) / (n + kappa + 1.0)


STATS = []


def run(Y, parent_codes, eval_days, hist_days, label, rows):
    F = Y.sum(axis=2)
    lam = F[:, hist_days].mean(axis=1).astype(float)      # mature rate of the FINAL count
    # E[V] = p*lam and E[U] = (1-p)*lam for a thinning of the final count, so the
    # mean unreported mass is (1-p)*lam -- NOT (1/p-1)*lam, which is what one gets
    # by writing lam for the expected *reported* count.
    for k in LAGS:
        Vh = Y[:, hist_days, : k + 1].sum(axis=2).sum(axis=1).astype(float)
        Nh = F[:, hist_days].sum(axis=1).astype(float)
        p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
        p_city = float(Vh.sum() / max(Nh.sum(), 1.0))

        p_par = np.full(len(Vh), p_city)
        if parent_codes is not None:
            npar = int(parent_codes.max()) + 1
            vp = np.bincount(parent_codes, weights=Vh, minlength=npar)
            np_ = np.bincount(parent_codes, weights=Nh, minlength=npar)
            pp = np.divide(vp, np_, out=np.full(npar, np.nan), where=np_ > 0)
            k_par = mom_kappa(pp, np_)
            p_par = shrink(pp, np_, p_city, k_par, p_city)[parent_codes]

        k_unit = mom_kappa(p_raw, Nh)
        p_unit = shrink(p_raw, Nh, p_par, k_unit, p_city)

        Ve = Y[:, eval_days, : k + 1].sum(axis=2).astype(float)
        Fe = F[:, eval_days].astype(float)

        mu = (1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam                 # mean unreported
        mu = np.minimum(mu, 3.0 * lam + 3.0)                          # guard
        # dispersion of the unreported mass, estimated on history
        Vh2 = Y[:, hist_days, : k + 1].sum(axis=2).astype(float)
        Fh2 = F[:, hist_days].astype(float)
        resid = (Fh2 - Vh2) - mu[:, None]
        phi = float((resid ** 2).mean() / max(mu.mean(), 1e-6))
        pred_med = Ve + poisson_median(mu)[:, None]
        pred_mean = Ve + mu[:, None]

        for name, P in (("raw", Ve),
                        ("rate_global", Ve / max(p_city, 1e-6)),
                        ("rate_unit", Ve / np.maximum(p_unit, 1e-3)[:, None]),
                        ("disc_median", pred_med),
                        ("nb_median", Ve + nb_median(mu, phi)[:, None]),
                        ("disc_mean", pred_mean)):
            rows.append(dict(res=label, lag=k, est=name, n=int(Ve.size),
                             mae=float(np.abs(P - Fe).mean()),
                             rmse=float(np.sqrt(((P - Fe) ** 2).mean())),
                             bias=float((P - Fe).mean())))
        rows.append(dict(res=label, lag=k, est="mean_mu", n=int(Ve.size),
                         mae=float(mu.mean()), rmse=0.0, bias=0.0))
        rows.append(dict(res=label, lag=k, est="phi", n=int(Ve.size),
                         mae=phi, rmse=0.0, bias=0.0))

        # where the gain comes from, by quintile of the expected unreported mass
        Ab = np.abs(Ve - Fe)
        Ao = np.abs(pred_med - Fe)
        g = np.digitize(mu, np.quantile(mu, [0.2, 0.4, 0.6, 0.8]))
        for q in range(5):
            m = (g == q)
            if m.sum() == 0:
                continue
            b, o = float(Ab[m].sum()), float(Ao[m].sum())
            STATS.append(dict(res=label, lag=k, q=q + 1,
                              mu_mean=float(mu[m].mean()),
                              n=int(m.sum() * Ve.shape[1]),
                              changed_share=float((Ao[m] != Ab[m]).mean()),
                              base_abs=b, ours_abs=o,
                              red_pct=100.0 * (1.0 - o / b)))


def main():
    df = pd.read_parquet(SRC, columns=[":id", "fr_dt", "rpt_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))

    all_days = int(df["day"].max()) + 1
    eval_days = np.array([(d - day0).days for d in
                          pd.date_range(EVAL_START, EVAL_END, freq="D")])
    hist_days = np.setdiff1d(np.arange(all_days), eval_days)

    rows = []
    for unit, label in (("pct", "precinct"), ("cell", "grid")):
        codes, uniq = pd.factorize(df[unit])
        Y = np.zeros((len(uniq), all_days, K_MAX + 1), dtype=np.int16)
        np.add.at(Y, (codes, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
        parent = None
        if label == "grid":
            _, pct_uniq = pd.factorize(df["pct"])
            pcode = pd.Categorical(df["pct"], categories=pct_uniq).codes
            ccode = pd.Categorical(df[unit], categories=uniq).codes
            parent = (pd.Series(pcode).groupby(ccode)
                      .agg(lambda s: s.value_counts().index[0])
                      .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())
        run(Y, parent, eval_days, hist_days, label, rows)
        del Y

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "w5c_metrics.csv"), index=False)
    for res in ("precinct", "grid"):
        print(f"\n== {res}")
        sub = out[(out.res == res) & (~out.est.isin(["mean_mu"]))]
        print(sub.pivot(index="lag", columns="est", values="mae").round(4).to_string())
        print("mean expected unreported mass per unit-day:",
              out[(out.res == res) & (out.est == "mean_mu")]
              .set_index("lag")["mae"].round(3).to_dict())
    with open(os.path.join(OUT, "w5c_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "w5c_bymu.json"), "w", encoding="utf-8") as f:
        json.dump(STATS, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
