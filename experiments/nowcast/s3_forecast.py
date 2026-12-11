"""S3: does nowcasting the last few days improve a next-week forecast?

Protocol
--------
At each snapshot day s in the test window we forecast the total number of
offences in unit u over days s+1..s+7.

Predictor (identical for both inputs, only the input series differs):
    forecast = (observed total over the last 7 days) * g_u
where g_u is the average ratio "next-7-day total / last-7-day total" estimated
from data older than `maturity` days (no leakage).

Two inputs
    RAW       : the series as a police analyst would see it at snapshot s
                (days s and s-1 are still incomplete)
    CORRECTED : the same series with the last `fix_lags` days divided by the
                historical completion rate c(k | unit) estimated from history.

Metric: MAE of the 7-day total.  Reported per lag-fix setting so the marginal
value of correcting 0/1/2/3 days is visible.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K_MAX = 30
MATURITY = 400


def load():
    df = pd.read_parquet(os.path.join(DATA, "nyc_complaints.parquet"))
    df = df[df["fr_dt"] >= pd.Timestamp("2015-01-01")].copy()
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    df["unit"] = pd.to_numeric(df["pct"], errors="coerce").fillna(-1).astype(int).astype(str)
    return df, day0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA)
    args = ap.parse_args()

    df, day0 = load()
    units = sorted(df["unit"].unique())
    U = len(units)
    snap = df["fr_dt"].max().normalize()
    D = (snap - day0).days + 1
    ui = pd.Categorical(df["unit"], categories=units).codes
    Y = np.zeros((U, D, K_MAX + 1), dtype=np.int32)
    np.add.at(Y, (ui, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    F = Y.sum(axis=2)                                        # final counts
    cum = np.cumsum(Y, axis=2)
    Vs = {k: np.cumsum(cum[:, :, k], axis=1).astype(np.float64) for k in range(0, 8)}
    Fc_u = np.cumsum(F, axis=1).astype(np.float64)

    def ratio(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    te0, te1 = pd.Timestamp("2023-11-28"), pd.Timestamp("2024-11-26")
    # snapshot days: need 7 days of future truth, so stop 7 days before the end
    days = np.array([(d - day0).days for d in pd.date_range(te0, te1, freq="D")])
    days = days[(days + 7) < D]

    rows = []
    for t in days:
        # visible series at snapshot t: day d has had (t-d) days to be reported
        vis = np.zeros((U, 7))
        for j, d in enumerate(range(t - 6, t + 1)):
            k = t - d
            vis[:, j] = Y[:, d, : k + 1].sum(axis=1)
        obs_raw = vis.sum(axis=1)

        h = t - MATURITY
        if h - 14 < 0:
            continue
        num = F[:, h + 1:h + 8].sum(axis=1)
        den = F[:, h - 13:h - 6].sum(axis=1)
        g = ratio(num, den)
        g = np.where(np.isfinite(g), g, np.nan)
        truth = F[:, t + 1:t + 8].sum(axis=1).astype(np.float64)
        obs_oracle = F[:, t - 6:t + 1].sum(axis=1).astype(np.float64)

        for fix_lags in (-1, 0, 1, 2, 3):
            if fix_lags == -1:
                obs = obs_oracle
            else:
                obs = obs_raw.copy()
                for k in range(fix_lags):
                    d = t - k
                    j = 6 - k
                    if d - MATURITY < 0:
                        continue
                    c = ratio(Vs[k][:, d - MATURITY], Fc_u[:, d - MATURITY])
                    c = np.clip(np.where(np.isfinite(c), c, 1.0), 0.05, 1.0)
                    obs += (vis[:, j] / c) - vis[:, j]
            pred = obs * g
            for u in range(U):
                if not np.isfinite(pred[u]) or truth[u] <= 0:
                    continue
                rows.append((t, fix_lags, units[u], float(truth[u]), float(pred[u]), float(obs_raw[u])))

    d = pd.DataFrame(rows, columns=["t", "fix_lags", "unit", "truth", "pred", "raw_obs"])
    d["abs_err"] = (d["pred"] - d["truth"]).abs()
    d["signed_err"] = d["pred"] - d["truth"]
    d.to_csv(os.path.join(args.out, "forecast_cells.csv"), index=False)

    summ = (d.groupby("fix_lags")
              .agg(n=("abs_err", "size"),
                   mae=("abs_err", "mean"),
                   bias=("signed_err", "mean"),
                   median_ae=("abs_err", "median"))
              .reset_index())
    base = summ.loc[summ.fix_lags == 0, "mae"].iloc[0]
    summ["mae_gain_vs_raw"] = 1 - summ["mae"] / base
    summ.to_csv(os.path.join(args.out, "forecast_metrics.csv"), index=False)
    print(summ.round(4).to_string(index=False))

    with open(os.path.join(args.out, "forecast_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"n": int(len(d)),
                   "mae_by_fix_lags": {int(r.fix_lags): float(r.mae) for r in summ.itertuples()},
                   "gain_vs_raw": {int(r.fix_lags): float(r.mae_gain_vs_raw) for r in summ.itertuples()}},
                  f, indent=2)
    print("wrote forecast_cells.csv / forecast_metrics.csv / forecast_summary.json")


if __name__ == "__main__":
    main()
