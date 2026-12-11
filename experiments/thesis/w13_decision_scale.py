"""P1-7: does reconstruction change which places a patrol would visit?

The decision experiment of Section 5.5 runs at the precinct support, where 10% of
the units is a quarter of the city.  This script repeats the exercise at every
support of the ladder, with three history windows, four budgets and four reporting
lags, so that the decision layer is measured the same way the estimation layer is.

Protocol, held fixed across supports:

  decision     at the end of week w, rank units by a reconstruction of the counts
               of the last h weeks (h = 1, 2, 4), built from reports whose lag is
               at most k days (k = 0, 1, 3, 7).  `persist` is the visible count of
               the week just ended, the strongest baseline that is available at
               decision time.
  budget       select the top q share of units, q in {1%, 5%, 10%, 20%}; cells are
               equal-area, so q of the units is q of the city's area at every
               support
  evaluation   the share of week w+1's matured incidents that falls inside the
               selected units, divided by the share the ex-post optimal selection
               would have obtained (so 1.0 is the ceiling)
  ties         masses of cells share a single value (usually 0); the ranking is
               drawn DRAWS times with random tie-breaking and the coverage is
               averaged over the draws, for every estimator and for the oracle

Everything estimated (completion shares, rates, dispersion) comes from days
outside the evaluation window, so a decision never sees a count that was not yet
reported.  The target is the week after the decision, not the week the ranking was
built from.

Run:  ../../.venv/Scripts/python.exe w13_decision_scale.py      (WIN=0,1,2)
Out:  data/decision_scale_w<WIN>.csv
"""

import os

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import poisson, nbinom

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")

WINDOW = os.environ.get("WIN", "2")            # 0, 1, 2 over WINDOWS
WINDOWS = [("2022-12-01", "2023-11-30"),
           ("2023-12-01", "2024-11-30"),
           ("2024-12-01", "2025-11-30")]
SIZES = (250, 500, 1000, 2000, 4000)
BUDGETS = (0.01, 0.05, 0.10, 0.20)
HISTS = (1, 2, 4)
LAGS = (0, 1, 3, 7)
DRAWS = 8
K_MAX = 30


def mom_kappa(p, n):
    ok = np.isfinite(p) & (n > 0)
    if ok.sum() < 10:
        return np.inf
    pbar = float(np.average(p[ok], weights=n[ok]))
    tau2 = float(np.average((p[ok] - pbar) ** 2, weights=n[ok])
                 - pbar * (1 - pbar) / n[ok].mean())
    if tau2 <= 1e-12:
        return np.inf
    return float(max(pbar * (1 - pbar) / tau2 - 1.0, 0.0))


def shrink(p_raw, n, p_par, kappa, p_city):
    out = np.where(np.isfinite(p_raw), p_raw, p_par)
    w = np.where(np.isfinite(kappa), n / (n + kappa), 1.0)
    return w * out + (1 - w) * p_par


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, n, pr), 0.0)
    return out


def load():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    df = df[df["pct"].notna()].copy()
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    x, y = tr.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    df["x"], df["y"] = x, y
    return df, day0


def lattice(df, size):
    ix = np.floor(df["x"].to_numpy() / size).astype(np.int64)
    iy = np.floor(df["y"].to_numpy() / size).astype(np.int64)
    key = ix * 100000 + iy
    uniq, code = np.unique(key, return_inverse=True)
    return code, len(uniq)


def daily(df, code, nunit, ndays, lag):
    """Count with reporting lag <= `lag`, per unit and day."""
    m = df["lag"].to_numpy() <= lag
    M = np.zeros((nunit, ndays), dtype=np.int32)
    np.add.at(M, (code[m], df["day"].to_numpy()[m]), 1)
    return M


def weekly(M, d0, ndays):
    """Sum days into whole weeks starting at d0 (trailing partial week dropped)."""
    nw = (ndays - d0) // 7
    if nw <= 0:
        return np.zeros((M.shape[0], 0), dtype=np.int64)
    blk = M[:, d0:d0 + 7 * nw].reshape(M.shape[0], nw, 7)
    return blk.sum(axis=2).astype(np.int64)


def coverage_curve(scores, actual, budgets, jitter):
    """Coverage of `actual` by the top q share of `scores`, oracle-normalised.

    Rows of `scores` are draws with fresh tie-breaking; returns one number per
    budget, averaged over draws.
    """
    u = len(actual)
    out = np.zeros(len(budgets))
    den = np.zeros(len(budgets))
    for d in range(scores.shape[0]):
        rs = scores[d]
        ra = actual + jitter[d] * 1e-6
        order_s = np.argsort(-rs)
        order_a = np.argsort(-ra)
        cum_a = np.cumsum(actual[order_a])
        for j, q in enumerate(budgets):
            k = max(1, int(round(q * u)))
            out[j] += actual[order_s[:k]].sum()
            den[j] += cum_a[k - 1]
    return out / np.maximum(den, 1e-9)


def main():
    df, day0 = load()
    ndays = int(df["day"].max()) + 1
    a, b = WINDOWS[int(WINDOW)]
    d_a = int((pd.Timestamp(a) - day0).days)
    d_b = int((pd.Timestamp(b) - day0).days)
    rng = np.random.default_rng(20261208)
    rows = []

    supports = list(SIZES) + ["precinct"]
    for size in supports:
        if size == "precinct":
            pcat = pd.Categorical(df["pct"].astype(int))
            code = np.asarray(pcat.codes)
            nunit = len(pcat.categories)
        else:
            code, nunit = lattice(df, size)

        F = daily(df, code, nunit, ndays, K_MAX)
        weeks_F = weekly(F, d_a, d_b + 1)
        nw = weeks_F.shape[1]
        if nw < 8:
            continue
        hist_mask = np.ones(ndays, bool)
        hist_mask[d_a:d_b + 1] = False

        # one tie-breaking jitter per draw, shared by every estimator and week
        jitter = [rng.random(nunit) * 1e-6 for _ in range(DRAWS)]

        for lag in LAGS:
            V = daily(df, code, nunit, ndays, lag)
            weeks_V = weekly(V, d_a, d_b + 1)

            Vh = V[:, hist_mask].sum(axis=1).astype(float)
            Nh = F[:, hist_mask].sum(axis=1).astype(float)
            lam_day = F[:, hist_mask].mean(axis=1).astype(float)
            p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
            pcat = pd.Categorical(df["pct"].astype(int))
            pc, pn = np.asarray(pcat.codes), len(pcat.categories)
            cnt = np.zeros((nunit, pn))
            np.add.at(cnt, (code, pc), 1)
            parent = cnt.argmax(axis=1)
            vp = np.bincount(parent, weights=np.nan_to_num(Vh), minlength=pn)
            np_ = np.bincount(parent, weights=Nh, minlength=pn)
            pp = np.divide(vp, np_, out=np.full(pn, np.nan), where=np_ > 0)
            p_par = shrink(pp, np_, p_city, mom_kappa(pp, np_), p_city)[parent]
            p_unit = shrink(p_raw, Nh, p_par, mom_kappa(p_raw, Nh), p_city)

            mu_day = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam_day,
                                3.0 * lam_day + 3.0)
            Vd = V[:, hist_mask].astype(float)
            Fd = F[:, hist_mask].astype(float)
            phi = float((((Fd - Vd) - mu_day[:, None]) ** 2).mean()
                        / max(mu_day.mean(), 1e-6))

            for h in HISTS:
                if nw <= h:
                    continue
                cs = np.concatenate([np.zeros((nunit, 1), dtype=np.int64),
                                     np.cumsum(weeks_V, axis=1)], axis=1)
                est_counts = cs[:, h:] - cs[:, :-h]        # (unit, weeks-h+1)
                mu_h = mu_day[:, None] * (7.0 * h)

                bank = {"raw": est_counts.astype(float),
                        "division": est_counts / np.maximum(p_unit, 1e-3)[:, None],
                        "mean": est_counts + mu_h,
                        "median": est_counts + nb_median(mu_h.ravel(), phi)
                        .reshape(mu_h.shape)}
                if h == 1:
                    # matured count of the week just ended: the retrospective
                    # analogue of already knowing last week's true count, which no
                    # live system has.  A strong baseline, not a predictor.
                    bank["persist"] = weeks_F[:, :-1].astype(float)
                for name, est in bank.items():
                    acc = np.zeros(len(BUDGETS))
                    n_weeks = 0
                    for i in range(h, nw):
                        actual = weeks_F[:, i].astype(float)
                        if actual.sum() == 0:
                            continue
                        scores = np.vstack([est[:, i - h] + jt
                                            for jt in jitter])
                        acc += coverage_curve(scores, actual, BUDGETS, jitter)
                        n_weeks += 1
                    if n_weeks == 0:
                        continue
                    for j, q in enumerate(BUDGETS):
                        rows.append(dict(support=str(size), lag=lag, hist=h,
                                         budget=q, est=name,
                                         cov=float(acc[j] / n_weeks),
                                         weeks=n_weeks, units=nunit))
        print("done", size, flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "decision_scale_w%s.csv" % WINDOW), index=False)
    print(out[(out["lag"] == 0) & (out["hist"] == 1) & (out["budget"] == 0.10)]
          .pivot_table(index="support", columns="est", values="cov").round(4).to_string())


if __name__ == "__main__":
    main()
