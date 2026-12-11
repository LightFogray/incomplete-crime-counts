"""Single protocol for every main table.

One code path, three rolling 12-month windows, two supports, four lags.  Every
number in Tables 2-4 and in the quintile decomposition comes from here, so the
tables cannot disagree with each other.

  history for a window : all days outside it (never inside)
  lam                  : mean FINAL count per unit-day on that history
  mu                   : (1 - p) * lam        <- thinning of the final count
  phi                  : method of moments on (F - V - mu) over the history
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
CELL, K_MAX = 0.01, 30
LAGS = (0, 1, 3, 7)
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
    var_obs = float((w * (p - pbar) ** 2).sum())
    var_bin = float((p * (1.0 - p)).sum() / nn.sum())
    tau2 = max(var_obs - var_bin, 0.0)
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
        n = mu / (phi - 1.0)
        nn = np.maximum(n, 1e-6)
        pr = np.clip(nn / (nn + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, nn, pr), 0.0)
    return out


def one_window(df, day0, a, b, rows, qrows, drows):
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

        parent = None
        if label == "grid":
            puniq = pd.Index(sorted(df["pct_s"].unique()))
            pc = pd.Categorical(df["pct_s"], categories=puniq).codes
            cc = codes
            parent = (pd.Series(pc).groupby(cc).agg(lambda s: s.value_counts().index[0])
                      .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())
        boro = df["boro_nm"].fillna("NA").to_numpy()
        buniq = sorted(pd.unique(boro))
        bc = pd.Categorical(boro, categories=buniq).codes
        bof = (pd.Series(bc).groupby(codes).agg(lambda s: s.value_counts().index[0])
               .reindex(range(len(uniq))).fillna(len(buniq) - 1).astype(int).to_numpy())
        bname = np.array(buniq)[bof]

        for k in LAGS:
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
                p_par = shrink(pp, np_, p_city, mom_kappa(pp, np_), p_city)[parent]
            p_unit = shrink(p_raw, Nh, p_par, mom_kappa(p_raw, Nh), p_city)

            Ve = Y[:, ed, : k + 1].sum(axis=2).astype(float)
            Fe = F[:, ed].astype(float)
            mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
            Vh2 = Y[:, hd, : k + 1].sum(axis=2).astype(float)
            Fh2 = F[:, hd].astype(float)
            phi = float((((Fh2 - Vh2) - mu[:, None]) ** 2).mean() / max(mu.mean(), 1e-6))

            p_raw_f = np.where(np.isfinite(p_raw), p_raw, p_unit)
            # descriptive quantities on the same lattice and with the same
            # p and lam as the estimators, so that Section 5.2 cannot disagree
            # with the tables
            drows.append(dict(res=label, window=tag, lag=k, units=int(len(uniq)),
                              lam=float(Fe.mean()), p=float(p_unit.mean()),
                              mu=float(mu.mean()),
                              mu_real=float((Fe - Ve).mean()),
                              share_complete=float((Fe == Ve).mean()),
                              share_zero=float((Ve == 0).mean())))

            preds = {"raw": Ve,
                     "rate_global": Ve / max(p_city, 1e-6),
                     "rate_raw": Ve / np.maximum(p_raw_f, 1e-3)[:, None],
                     "rate_unit": Ve / np.maximum(p_unit, 1e-3)[:, None],
                     "rate_round": np.round(Ve / np.maximum(p_unit, 1e-3)[:, None]),
                     "mean_round": np.round(Ve + mu[:, None]),
                     "mean_mu": Ve + mu[:, None],
                     "nb_median": Ve + nb_median(mu, phi)[:, None]}
            masks = {"all": np.ones(len(uniq), bool)}
            for bn in buniq:
                masks[bn] = (bname == bn)
            for name, P in preds.items():
                for mn, m in masks.items():
                    err = float(np.abs(P[m] - Fe[m]).mean())
                    rows.append(dict(res=label, window=tag, lag=k, est=name, subset=mn,
                                     mae=err, phi=phi, mu=float(mu.mean()),
                                     p=float(p_city), n=int(m.sum() * Ve.shape[1])))

            if os.environ.get("DUMP") and tag == WINDOWS[1][0][:7] and k == 0:
                np.savez(os.path.join(OUT, "boot_%s.npz" % label),
                         raw=np.abs(Ve - Fe),
                         med=np.abs(preds["nb_median"] - Fe),
                         div=np.abs(preds["rate_unit"] - Fe),
                         mean=np.abs(preds["mean_mu"] - Fe),
                         lam=lam, mu=mu)

            if label == "grid":
                q = np.quantile(mu, [0.2, 0.4, 0.6, 0.8])
                g = np.digitize(mu, q)
                for qi in range(5):
                    m = g == qi
                    if m.sum() == 0:
                        continue
                    base = np.abs(Ve[m] - Fe[m])
                    med = np.abs(Ve[m] + nb_median(mu, phi)[:, None][m] - Fe[m])
                    mean = np.abs(Ve[m] + mu[:, None][m] - Fe[m])
                    qrows.append(dict(window=tag, lag=k, quintile=qi + 1,
                                      mu=float(mu[m].mean()),
                                      changed=float((nb_median(mu, phi)[m] > 0).mean()),
                                      base=float(base.mean()), med=float(med.mean()),
                                      mean=float(mean.mean()),
                                      red_pct=100.0 * (1.0 - med.mean() / max(base.mean(), 1e-9))))
        del Y, F
    return rows, qrows


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon", "boro_nm"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    # 82 records carry no precinct code.  They are dropped rather than kept as a
    # residual unit: an all-zero unit-day bucket would enter every error average
    # and would inflate the share of unit-days that are already complete.
    df = df[df["pct"].notna()].copy()
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].fillna(-1).astype(int).astype(str)

    rows, qrows, drows = [], [], []
    for a, b in WINDOWS:
        print(f"window {a}..{b}")
        one_window(df, day0, a, b, rows, qrows, drows)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "main_metrics.csv"), index=False)
    pd.DataFrame(qrows).to_csv(os.path.join(OUT, "quintiles.csv"), index=False)
    pd.DataFrame(drows).to_csv(os.path.join(OUT, "descriptives.csv"), index=False)

    d = pd.DataFrame(rows)
    d = d[d.subset == "all"]
    for (res, win), g in d.groupby(["res", "window"]):
        t = g.pivot_table(index="lag", columns="est", values="mae")
        print(f"\n== {res} {win}\n{t.round(4).to_string()}")


if __name__ == "__main__":
    main()
