"""W4: does the correction change decisions, not just squared error?

Weekly block task: at the end of week t, pick the top 10% of precincts to
patrol in week t+1.  Utility = share of next week's incidents that actually
fall in the chosen set, divided by the share the oracle set would capture.

Scores compared, all built from the same visible data at lag k:
  raw        visible count of the week
  rate_unit  visible count divided by the unit's completion rate
  nb_median  visible count plus 7 * median of the unreported mass
  persist    final count of the PREVIOUS week (best naive baseline)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
K_MAX = 30
LAGS = (0, 1, 3, 7)
WINDOWS = [("2022-12-01", "2023-11-30"),
           ("2023-12-01", "2024-11-30"),
           ("2024-12-01", "2025-11-30")]
TOP_FRAC = 0.10


def nb_median(mu):
    from scipy.stats import nbinom, poisson
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi_global["v"] > 1.0 + 1e-9:
        n = np.maximum(mu / (phi_global["v"] - 1.0), 1e-6)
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
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1 - pbar) / tau2 - 1.0, 0.0))


phi_global = {"v": 1.0}


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    # same record set as the main tables: no residual bucket for records
    # that carry no precinct code
    df = df[df["pct"].notna()].copy()
    df["unit"] = df["pct"].fillna(-1).astype(int).astype(str)
    uniq = pd.Index(sorted(df["unit"].unique()))
    all_days = int(df["day"].max()) + 1
    codes = pd.Categorical(df["unit"], categories=uniq).codes
    Y = np.zeros((len(uniq), all_days, K_MAX + 1), dtype=np.int16)
    np.add.at(Y, (codes, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    F = Y.sum(axis=2).astype(float)
    del codes

    rows = []
    for ws, we in WINDOWS:
        ev0 = (pd.Timestamp(ws) - day0).days
        ev1 = (pd.Timestamp(we) - day0).days
        hist = np.arange(ev0)
        weeks = [(d, min(d + 7, ev1 + 1)) for d in range(ev0, ev1 + 1, 7)]
        weeks = [(a, b) for a, b in weeks if b - a == 7 and b <= ev1 + 1]
        for k in LAGS:
            Vh = Y[:, hist, : k + 1].sum(axis=2).sum(axis=1).astype(float)
            Nh = F[:, hist].sum(axis=1)
            p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
            p_unit = shrink(p_raw, Nh, np.full(len(Vh), p_city),
                            mom_kappa(p_raw, Nh), p_city)
            lam = F[:, hist].mean(axis=1)
            mu_day = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3 * lam + 3)
            Vh2 = Y[:, hist, : k + 1].sum(axis=2).astype(float)
            Fh2 = F[:, hist]
            phi_global["v"] = float((((Fh2 - Vh2) - mu_day[:, None]) ** 2).mean()
                                    / max(mu_day.mean(), 1e-6))

            nk = max(1, int(round(TOP_FRAC * len(uniq))))
            eff = {m: [] for m in ("raw", "rate_unit", "nb_median", "persist", "oracle")}
            captured = {m: [] for m in eff}
            for (a, b) in weeks:
                visible = Y[:, a:b, : k + 1].sum(axis=(1, 2)).astype(float)
                truth = F[:, a:b].sum(axis=1)
                prev = F[:, a - 7:a].sum(axis=1) if a - 7 >= 0 else np.zeros(len(uniq))
                sc = {
                    "raw": visible,
                    "rate_unit": visible / np.maximum(p_unit, 1e-3),
                    "nb_median": visible + 7 * nb_median(mu_day),
                    "persist": prev,
                }
                best = np.sort(truth)[-nk:].sum()
                if best <= 0:
                    continue
                for m, s in sc.items():
                    top = np.argsort(-s)[:nk]
                    captured[m].append(float(truth[top].sum()))
                    eff[m].append(float(truth[top].sum() / best))
                eff["oracle"].append(1.0)
            for m in ("raw", "rate_unit", "nb_median", "persist"):
                rows.append(dict(window=ws, lag=k, est=m,
                                 eff=float(np.mean(eff[m])),
                                 captured=float(np.mean(captured[m])),
                                 n_weeks=len(eff[m])))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "w4_decision.csv"), index=False)
    print(out.pivot_table(index=["window", "lag"], columns="est", values="eff").round(4).to_string())
    agg = out.groupby(["lag", "est"])["eff"].agg(["mean", "min", "max"]).round(4)
    print("\n", agg.to_string())
    json.dump({f"{k}|{e}": v for (k, e), v in
               out.groupby(["lag", "est"])["eff"].mean().items()},
              open(os.path.join(OUT, "w4_verdict.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
