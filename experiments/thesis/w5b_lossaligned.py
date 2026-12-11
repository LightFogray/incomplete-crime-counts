"""W5b: is the right fix a better *rate*, or a different *estimator*?

W5 showed that partial pooling of the completion rate barely moves the grid
result (EB 0.4950 vs global 0.4969 vs raw 0.4392).  The failure is therefore
not the variance of p-hat: dividing by any p < 1 inflates the many cell-days
that were already complete, and MAE punishes that inflation.

This script tests the alternative: match the estimator to the loss.
  * mean-optimal   : E[F | V]        (what rate scaling approximates)
  * median-optimal : median[F | V]   (what MAE actually wants)
Both maps are estimated on history only, per resolution and per lag, and then
applied to the evaluation window.

Frozen criterion: the median map must beat the raw count at BOTH resolutions
and beat rate scaling at the grid.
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
MIN_N = 200


def conditional_maps(v_hist, f_hist, vmax=40):
    """median and mean of F given V, smoothed over V for sparse cells."""
    vmax = int(min(max(v_hist.max(), 1), vmax))
    med = np.full(vmax + 1, np.nan)
    mean = np.full(vmax + 1, np.nan)
    cnt = np.zeros(vmax + 1, dtype=int)
    vv = np.clip(v_hist.astype(int), 0, vmax)
    order = np.argsort(vv, kind="stable")
    vv_s, ff_s = vv[order], f_hist[order]
    bounds = np.searchsorted(vv_s, np.arange(vmax + 2))
    for v in range(vmax + 1):
        seg = ff_s[bounds[v]:bounds[v + 1]]
        cnt[v] = len(seg)
        if len(seg):
            med[v] = np.median(seg)
            mean[v] = seg.mean()
    # fill sparse / missing V by linear interpolation of the reliable ones
    ok = cnt >= MIN_N
    if ok.sum() >= 2:
        xs = np.arange(vmax + 1)[ok]
        med = np.interp(np.arange(vmax + 1), xs, med[ok])
        mean = np.interp(np.arange(vmax + 1), xs, mean[ok])
    else:
        med = np.nan_to_num(med)
        mean = np.nan_to_num(mean)
    # enforce monotone non-decreasing (pool adjacent violators)
    med = np.maximum.accumulate(med)
    mean = np.maximum.accumulate(mean)
    return med, mean


def run(Y, eval_days, hist_days, label):
    F = Y.sum(axis=2)
    rows = []
    for k in LAGS:
        Vh = Y[:, hist_days, : k + 1].sum(axis=2).astype(np.int32)
        Fh = F[:, hist_days].astype(np.int32)
        med, mean = conditional_maps(Vh.ravel(), Fh.ravel())

        Ve = Y[:, eval_days, : k + 1].sum(axis=2).astype(np.int32)
        Fe = F[:, eval_days].astype(np.float64)

        p = Vh.sum() / max(Fh.sum(), 1)
        vmax = len(med) - 1
        idx = np.clip(Ve, 0, vmax)
        pred_med = med[idx]
        pred_mean = mean[idx]
        pred_scale = Ve.astype(float) / max(p, 1e-6)

        for name, P in (("raw", Ve.astype(float)), ("rate_global", pred_scale),
                        ("cond_mean", pred_mean), ("cond_median", pred_med)):
            rows.append(dict(res=label, lag=k, est=name, n=int(Ve.size),
                             mae=float(np.abs(P - Fe).mean()),
                             rmse=float(np.sqrt(((P - Fe) ** 2).mean())),
                             bias=float((P - Fe).mean())))
        # coverage of the correction: what share of cells does scaling inflate?
        rows.append(dict(res=label, lag=k, est="share_inflated", n=int(Ve.size),
                         mae=float((Ve > 0).mean()), rmse=0.0, bias=0.0))
    return rows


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
        rows += run(Y, eval_days, hist_days, label)
        del Y

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "w5b_metrics.csv"), index=False)
    for res in ("precinct", "grid"):
        print(f"\n== {res}")
        sub = out[(out.res == res) & (out.est != "share_inflated")]
        print(sub.pivot(index="lag", columns="est", values="mae").round(4).to_string())
        sh = out[(out.res == res) & (out.est == "share_inflated")]
        print("share of cells with V>0:", sh.set_index("lag")["mae"].round(3).to_dict())
    with open(os.path.join(OUT, "w5b_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
