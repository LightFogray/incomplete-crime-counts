"""W2: error budget of the 7-day forecast.

One predictor, four feeding states.  The predictor is the one used throughout
this project (S3): per-precinct growth ratio g_u estimated at maturity, times
the observed count of the last seven days.  Only the STATE changes:

  k=0    visible counts at lag 0  (what an analyst sees today)
  k=1..3 last k days reconstructed by the W5c discrete-median estimator
  oracle final counts (ceiling)

Gaps between rungs are the budget: the k=0 -> oracle gap is what incomplete
reporting costs; the k=0 -> k=3 part of it is what an estimator of the
unreported mass can recover without any new information.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
K_MAX = 30
MATURITY = 400
WINDOWS = [("2022-12-01", "2023-11-30"),
           ("2023-12-01", "2024-11-30"),
           ("2024-12-01", "2025-11-30")]


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, n, pr), 0.0)
    return out


def main():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")]
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    # same record set as the main tables: no residual bucket for records
    # that carry no precinct code
    df = df[df["pct"].notna()].copy()
    df["unit"] = df["pct"].fillna(-1).astype(int).astype(str)
    units = pd.Index(sorted(df["unit"].unique()))
    U = len(units)
    D = int(df["day"].max()) + 1
    ui = pd.Categorical(df["unit"], categories=units).codes
    Y = np.zeros((U, D, K_MAX + 1), dtype=np.int32)
    np.add.at(Y, (ui, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    F = Y.sum(axis=2).astype(np.float64)
    cum = np.cumsum(Y, axis=2)
    Vs = {k: np.cumsum(cum[:, :, k], axis=1).astype(np.float64) for k in range(4)}
    Fc = np.cumsum(F, axis=1)
    del ui

    rows = []
    for ws, we in WINDOWS:
        d0 = (pd.Timestamp(ws) - day0).days
        d1 = min((pd.Timestamp(we) - day0).days, D - 8)
        for t in range(max(d0, MATURITY + 14), d1):
            vis = np.zeros((U, 7))
            for j, d in enumerate(range(t - 6, t + 1)):
                k = t - d
                vis[:, j] = Y[:, d, : k + 1].sum(axis=1)
            obs_raw = vis.sum(axis=1)

            h = t - MATURITY
            num = F[:, h + 1:h + 8].sum(axis=1)
            den = F[:, h - 13:h - 6].sum(axis=1)
            g = np.where(den > 0, num / den, np.nan)
            g = np.where(np.isfinite(g), g, 1.0)
            g = np.clip(g, 0.2, 5.0)

            truth = F[:, t + 1:t + 8].sum(axis=1)
            lam = F[:, max(0, t - 400):t].mean(axis=1)
            lam = np.maximum(lam, 0.05)

            def corrected(n_days):
                obs = obs_raw.copy()
                for j in range(1, n_days + 1):
                    d = t - 6 + (6 - (j - 1))      # last j days
                    k = t - d
                    if d - MATURITY < 0:
                        continue
                    c = np.divide(Vs[k][:, d - MATURITY], Fc[:, d - MATURITY],
                                  out=np.full(U, np.nan), where=Fc[:, d - MATURITY] > 0)
                    c = np.clip(np.where(np.isfinite(c), c, 1.0), 0.05, 1.0)
                    mu = (1.0 - np.clip(c, 1e-2, 1.0)) * lam
                    obs = obs + nb_median(mu, 1.0)
                return obs

            states = {f"k={n}": corrected(n) for n in (0, 1, 2, 3)}
            states["oracle"] = F[:, t - 6:t + 1].sum(axis=1)
            for name, obs in states.items():
                pred = obs * g
                ok = np.isfinite(pred) & (truth > 0)
                if not ok.any():
                    continue
                err = np.abs(pred[ok] - truth[ok])
                rows.append(dict(window=ws, day=int(t), state=name,
                                 mae=float(err.mean()), n=int(ok.sum()),
                                 bias=float((pred[ok] - truth[ok]).mean())))

    d = pd.DataFrame(rows)
    summ = d.groupby(["window", "state"]).agg(
        mae=("mae", "mean"), bias=("bias", "mean"), n=("n", "sum")).reset_index()
    summ.to_csv(os.path.join(OUT, "w2_budget.csv"), index=False)
    print(summ.pivot_table(index="window", columns="state", values="mae").round(3).to_string())

    out = {}
    for w, sub in summ.groupby("window"):
        s = sub.set_index("state")["mae"]
        base, orc = s["k=0"], s["oracle"]
        rec = base - orc
        out[w] = {"baseline": float(base), "oracle": float(orc),
                  "recoverable_pct": float(100 * rec / base),
                  "rungs": {k: float(v) for k, v in s.items()},
                  "share_of_recoverable_pct": {
                      k: float(100 * (base - v) / rec) for k, v in s.items() if k != "k=0"}}
    pool = summ.groupby("state")["mae"].mean()
    base, orc = pool["k=0"], pool["oracle"]
    out["pooled"] = {"baseline": float(base), "oracle": float(orc),
                     "recoverable_pct": float(100 * (base - orc) / base),
                     "share_of_recoverable_pct": {
                         k: float(100 * (base - v) / (base - orc))
                         for k, v in pool.items() if k != "k=0"}}
    json.dump(out, open(os.path.join(OUT, "w2_verdict.json"), "w"), indent=1)
    print("\npooled baseline %.3f oracle %.3f recoverable %.2f%%"
          % (base, orc, 100 * (base - orc) / base))
    for k, v in pool.items():
        print(f"  {k:7s} MAE {v:8.3f}  gain {100*(1-v/base):+6.2f}%"
              f"  share {100*(base-v)/(base-orc):6.1f}%")


if __name__ == "__main__":
    main()
