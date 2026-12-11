"""E4: the same three estimators at a second agency.

Los Angeles County Sheriff's Department, incidents reported in 2026 (the service
is a year-to-date snapshot). Two supports: the station that filed the incident
(53 units) and a 0.01 degree grid. Same protocol as the New York analysis:
completion share and mature mean taken from days outside the evaluation window,
three predictors, one absolute loss.

Outputs
    data/lasd_triangle.csv
    data/lasd_scale.csv
    data/lasd_summary.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K_MAX = 30
CELL = 0.01


def mom_kappa(p, n):
    ok = np.isfinite(p) & (n > 0)
    if ok.sum() < 10:
        return float("inf")
    pbar = float(np.average(p[ok], weights=n[ok]))
    tau2 = float(np.average((p[ok] - pbar) ** 2, weights=n[ok]) - pbar * (1 - pbar) / n[ok].mean())
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1 - pbar) / tau2 - 1.0, 0.0))


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, n, pr), 0.0)
    return out


def main():
    df = pd.read_parquet(os.path.join(DATA, "lasd.parquet"))
    raw = df.copy()
    df = df.rename(columns={"LATITUDE": "lat", "LONGITUDE": "lon"})
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon", "INCIDENT_DATE", "INCIDENT_REPORTED_DATE"])
    print("kept", len(df), "of", 106291, "bbox", df["lat"].min(), df["lat"].max(), df["lon"].min(), df["lon"].max())
    df = df[(df["delay_days"] >= 0) & (df["delay_days"] <= K_MAX)]
    # the snapshot only contains incidents reported in 2026; keep incidents that
    # occurred in the same window so that the triangle is not dominated by old cases
    df = df[df["INCIDENT_DATE"] >= pd.Timestamp("2026-01-01")].copy()
    day0 = df["INCIDENT_DATE"].min().normalize()
    df["day"] = (df["INCIDENT_DATE"].dt.normalize() - day0).dt.days
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))
    df["unit_s"] = df["UNIT_NAME"].fillna("NA").astype(str)

    # triangle on the whole extract, which is the one Section 3.4 compares with
    # New York: the analysis sample is truncated at 30 days and so cannot be used
    # to describe the tail
    pd.DataFrame([
        dict(lag=k, share=float((raw["delay_days"] <= k).mean()))
        for k in (0, 1, 3, 7, 14, 30)
    ]).to_csv(os.path.join(DATA, "lasd_triangle_all.csv"), index=False)

    tri = []
    for k in (0, 1, 3, 7, 14, 30):
        tri.append(dict(lag=k, share=float((df["delay_days"] <= k).mean())))
    pd.DataFrame(tri).to_csv(os.path.join(DATA, "lasd_triangle.csv"), index=False)

    ndays = int(df["day"].max()) + 1
    rows = []
    for unit, label in (("unit_s", "station"), ("cell", "grid")):
        uniq = pd.Index(sorted(df[unit].unique()))
        codes = pd.Categorical(df[unit], categories=uniq).codes
        Y = np.zeros((len(uniq), ndays, K_MAX + 1), dtype=np.int16)
        np.add.at(Y, (codes, df["day"].to_numpy(), df["delay_days"].to_numpy()), 1)
        F = Y.sum(axis=2)

        # One evaluation window: days 30..150 before the snapshot. The last 30
        # days are excluded because a day younger than K_MAX days cannot have
        # its full 30-day count yet (right censoring); history is everything else.
        ed = np.arange(max(0, ndays - 150), max(1, ndays - 30))
        # History must also exclude the last K_MAX+1 days: a day that is younger
        # than the correction horizon cannot show its full 30-day count, and
        # including it biases the completion share and the mature mean downward.
        # TRAIN_GAP pushes the end of the training window further back from the
        # evaluation window; TRAIN_GAP=0 is the paper protocol, larger values are
        # the alignment audit described in the text
        # TRAIN_GAP cuts the last GAP days before the evaluation window as well,
        # which is the alignment audit: with GAP=60 the parameters are estimated
        # only from days at least 90 days before the snapshot
        gap = int(os.environ.get("TRAIN_GAP", "0"))
        hd = np.arange(0, max(0, int(ed.min()) - gap))
        lam = F[:, hd].mean(axis=1).astype(float)
        for k in (0, 1, 3, 7):
            Vh = Y[:, hd, : k + 1].sum(axis=2).sum(axis=1).astype(float)
            Nh = F[:, hd].sum(axis=1).astype(float)
            p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
            kap = mom_kappa(p_raw, Nh)
            p_raw = np.where(np.isfinite(p_raw), p_raw, p_city)
            if np.isfinite(kap):
                p = (Nh * p_raw + kap * p_city + p_city) / (Nh + kap + 1.0)
            else:
                p = np.full_like(p_raw, p_city)
            mu = np.minimum((1.0 - np.clip(p, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
            Vh2 = Y[:, hd, : k + 1].sum(axis=2).astype(float)
            Fh2 = F[:, hd].astype(float)
            phi = float((((Fh2 - Vh2) - mu[:, None]) ** 2).mean() / max(mu.mean(), 1e-6))

            rows.append(dict(res=label, lag=k, est="__diag__", mae=float("nan"),
                             mu=float(mu.mean()), p=float(p_city), phi=phi,
                             share_mu_above_ln2=float((mu > np.log(2)).mean()),
                             mu_median=float(np.median(mu)),
                             units=int(len(uniq)), days=int(len(ed)),
                             n=int(len(uniq) * len(ed))))
            Ve = Y[:, ed, : k + 1].sum(axis=2).astype(float)
            Fe = F[:, ed].astype(float)
            preds = {"raw": Ve,
                     "division": Ve / np.maximum(p, 1e-3)[:, None],
                     "division_round": np.round(Ve / np.maximum(p, 1e-3)[:, None]),
                     "mean_round": np.round(Ve + mu[:, None]),
                     "median": Ve + nb_median(mu, phi)[:, None],
                     "mean": Ve + mu[:, None]}
            for name, P in preds.items():
                rows.append(dict(res=label, lag=k, est=name,
                                 mae=float(np.abs(P - Fe).mean()),
                                 mu=float(mu.mean()), p=float(p_city), phi=phi,
                                 units=int(len(uniq)), days=int(len(ed)),
                                 n=int(len(uniq) * len(ed))))

    out = pd.DataFrame(rows)
    suffix = os.environ.get("OUT_SUFFIX", "")
    out.to_csv(os.path.join(DATA, f"lasd_scale{suffix}.csv"), index=False)
    summary = {"incidents": int(len(df)),
               "stations": int(df["unit_s"].nunique()),
               "grid_cells": int(df["cell"].nunique()),
               "span": [str(df["INCIDENT_DATE"].min()), str(df["INCIDENT_DATE"].max())],
               "triangle": tri}
    with open(os.path.join(DATA, "lasd_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    diag = out[out["est"] == "__diag__"][["res", "lag", "mu", "p", "phi",
                                          "share_mu_above_ln2", "mu_median"]]
    diag.to_csv(os.path.join(DATA, f"lasd_diag{suffix}.csv"), index=False)
    print("\n== diagnostics\n" + diag.round(4).to_string(index=False))
    out = out[out["est"] != "__diag__"]
    for res, g in out.groupby("res"):
        t = g.pivot_table(index="lag", columns="est", values="mae")
        print(f"\n== {res}\n{t.round(4).to_string()}")
        m = g.groupby("lag")[["mu", "p", "phi"]].first()
        print(m.round(3).to_string())
    print("\n" + json.dumps(summary["triangle"], ensure_ascii=False))


if __name__ == "__main__":
    main()
