"""E1: does the failure of the division survive rounding to integers?

A count map shows integers, but the completion-share correction returns
V/p, which is continuous. With p = 0.69 a cell showing one incident is
correction-ed to 1.45, and if the target count is one, rounding removes that
error entirely. The reviewer's objection is that part of the measured harm may
be an artefact of scoring real-valued predictions against integer counts.

This script scores five predictors on the same absolute loss, on the ladder of
supports and at the second agency:

    raw               V
    division          V / p
    division_round    round(V / p)
    mean_round        round(V + mu)
    median            V + Q_0.5(U)      (already integer)

Outputs data/round_curve.csv (New York ladder) and data/round_lasd.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom

import w7_scale as w7

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
WINDOW = ("2023-12-01", "2024-11-30")


def score(F, V, ed, hd, rows, size, shift, tag):
    lam = F[:, hd].mean(axis=1).astype(float)
    Nh = F[:, hd].sum(axis=1).astype(float)
    Vh = V[:, hd].sum(axis=1).astype(float)
    p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
    p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
    kap = w7.mom_kappa(p_raw, Nh)
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_city)
    p = (Nh * p_raw + kap * p_city + p_city) / (Nh + kap + 1.0) if np.isfinite(kap) else np.full_like(p_raw, p_city)
    mu = np.minimum((1.0 - np.clip(p, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)

    acc, den = 0.0, 0.0
    step = max(1, 4_000_000 // max(len(hd), 1))
    for s in range(0, F.shape[0], step):
        e = min(s + step, F.shape[0])
        r = (F[s:e][:, hd] - V[s:e][:, hd]).astype(np.float32) - mu[s:e, None].astype(np.float32)
        acc += float((r ** 2).sum())
        den += float(mu[s:e].sum()) * len(hd)
    phi = acc / max(den, 1e-6)

    Ve = V[:, ed].astype(float)
    Fe = F[:, ed].astype(float)
    # Same negative-binomial median as w7_scale: phi is estimated as the
    # variance-to-mean ratio (Sum r^2 / Sum mu), so the size parameter must be
    # mu/(phi-1) with p = n/(n+mu). Using n = 1/phi and p = 1/(1+phi*mu) would
    # reinterpret the same phi as a constant quadratic coefficient and inflate
    # the variance by mu at large mu.
    med = w7.nb_median(mu, phi)
    med = np.where(np.isfinite(med), med, 0.0)
    pp = np.maximum(p, 1e-3)[:, None]

    preds = {"raw": Ve,
             "division": Ve / pp,
             "division_round": np.round(Ve / pp),
             "mean_round": np.round(Ve + mu[:, None]),
             "median": Ve + med[:, None]}
    for name, P in preds.items():
        rows.append(dict(size_m=size, shift_m=int(shift), window=tag, est=name,
                         mae=float(np.abs(P - Fe).mean()), mu=float(mu.mean()),
                         p=float(p_city), phi=float(phi), units=int(F.shape[0]),
                         n=int(F.shape[0] * len(ed))))


def main():
    df, day0, ndays = w7.load()
    rows = []
    for size in w7.SIZES:
        for shift in (0, size // 2):
            F, V = w7.build(df, size, shift)
            ed = np.array([(d - day0).days for d in pd.date_range(*WINDOW, freq="D")])
            ed = ed[(ed >= 0) & (ed < ndays)]
            hd = np.setdiff1d(np.arange(ndays), ed)
            score(F, V, ed, hd, rows, size, shift, WINDOW[0][:7])
            print(f"size={size} shift={shift} units={F.shape[0]} done", flush=True)
            del F, V
    out = pd.DataFrame(rows)
    out.to_csv(f"{HERE}/round_curve.csv", index=False)

    pivot = out.pivot_table(index="size_m", columns="est", values="mae", aggfunc="mean")
    rel = 100.0 * (pivot.sub(pivot["raw"], axis=0)).div(pivot["raw"], axis=0)
    print("\nMAE by support (mean of the two origins)")
    print(pivot.round(4).to_string())
    print("\nrelative to raw, %")
    print(rel.round(2).to_string())


if __name__ == "__main__":
    main()
