"""Descriptive quantities used in Sections 3 and 5, computed on the same dense
unit-day lattice as the estimators so that every quoted number agrees.

For each support (police precinct, 0.01 deg grid cell) and each reporting lag k:
  lam      mean final incidents per unit-day        (lattice mean of Y)
  p        completion share at lag k from history   (expanding, maturity 400)
  mu_hat   expected unreported mass  (1/p - 1) * lam
  mu_real  realised unreported mass mean(Y - V_k)
  share_complete  share of unit-days with Y == V_k
  share_zero      share of unit-days with V_k == 0

Writes experiments/thesis/data/mass_numbers.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w5_rate_field import K_MAX, build  # noqa: E402

SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
LAGS = (0, 1, 3, 7)
WINDOWS = [("w1", "2022-12-01", "2023-11-30"),
           ("w2", "2023-12-01", "2024-11-30"),
           ("w3", "2024-12-01", "2025-11-30")]


def load():
    df = pd.read_parquet(SRC, columns=["fr_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"] - df["fr_dt"]).dt.days if "rpt_dt" in df else None
    return df, day0


def main():
    need = ["fr_dt", "rpt_dt", "pct", "lat", "lon"]
    df = pd.read_parquet(SRC, columns=need)
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]

    df["cell"] = (np.floor(df["lat"] / 0.01).astype(int).astype(str) + "_"
                  + np.floor(df["lon"] / 0.01).astype(int).astype(str))
    res = {}
    for unit in ("pct", "cell"):
        Y, uniq = build(df, unit)
        F = Y.sum(axis=2).astype(float)
        res[unit] = {"n_units": int(len(uniq)), "n_days": int(Y.shape[1])}
        for name, a, b in WINDOWS:
            ev = np.arange((pd.Timestamp(a) - day0).days,
                           (pd.Timestamp(b) - day0).days + 1)
            hist = np.arange(0, (pd.Timestamp(a) - day0).days - 400)
            block = {}
            for k in LAGS:
                Vh = Y[:, hist, : k + 1].sum(axis=2).sum(axis=1).astype(float)
                Nh = F[:, hist].sum(axis=1)
                p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
                p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
                p = np.where(np.isfinite(p_raw), p_raw, p_city)
                p = np.maximum(p, 1e-3)
                V = Y[:, ev, : k + 1].sum(axis=2).astype(float)
                Fe = F[:, ev]
                lam_hist = (F[:, hist].sum(axis=1) / max(len(hist), 1))
                mu_hat = float(np.mean((1.0 - np.clip(p, 1e-2, 1.0)) * lam_hist))
                block[f"k{k}"] = {
                    "p": float(p.mean()),
                    "lam": float(Fe.mean()),
                    "mu_hat": mu_hat,
                    "mu_real": float((Fe - V).mean()),
                    "share_complete": float((Fe == V).mean()),
                    "share_zero": float((V == 0).mean()),
                }
            res[unit][name] = block
        del Y, F

    with open(os.path.join(OUT, "mass_numbers.json"), "w") as f:
        json.dump(res, f, indent=1)
    for unit in ("pct", "cell"):
        print("==", unit, res[unit]["n_units"], "units")
        for name, _, _ in WINDOWS:
            b = res[unit][name]
            print(f" {name}: " + "  ".join(
                f"k{k}[p={b[f'k{k}']['p']:.3f} lam={b[f'k{k}']['lam']:.2f} "
                f"mu={b[f'k{k}']['mu_hat']:.2f}/{b[f'k{k}']['mu_real']:.2f} "
                f"cmp={b[f'k{k}']['share_complete']*100:.0f}% "
                f"z={b[f'k{k}']['share_zero']*100:.0f}%]"
                for k in LAGS))


if __name__ == "__main__":
    main()
