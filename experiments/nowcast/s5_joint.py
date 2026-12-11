"""S5: does a *better* nowcast improve the downstream 7-day forecast?

Chain tested here:
    (1) naive correction  : divide the last days by a historical completion rate
    (2) learned correction: GBM per day-lag predicting the final count
    (3) oracle            : the last week is already fully reported

If (2) does not beat (1) on the downstream forecast, the marginal value of a
new nowcasting network is negligible for this task -- which is the stop rule
the user set.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K_MAX = 30
MATURITY = 400
LAGS = [0, 1, 2, 3, 4, 5, 6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA)
    args = ap.parse_args()

    df = pd.read_parquet(os.path.join(DATA, "nyc_complaints.parquet"))
    df = df[df["fr_dt"] >= pd.Timestamp("2015-01-01")].copy()
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    df["unit"] = pd.to_numeric(df["pct"], errors="coerce").fillna(-1).astype(int).astype(str)
    units = sorted(df["unit"].unique())
    U = len(units)
    snap = df["fr_dt"].max().normalize()
    D = (snap - day0).days + 1
    ui = pd.Categorical(df["unit"], categories=units).codes

    Y = np.zeros((U, D, K_MAX + 1), dtype=np.int32)
    np.add.at(Y, (ui, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    F = Y.sum(axis=2)
    cum = np.cumsum(Y, axis=2)
    Vs = {k: np.cumsum(cum[:, :, k], axis=1).astype(np.float64) for k in LAGS}
    Fc_u = np.cumsum(F, axis=1).astype(np.float64)
    Fc = np.cumsum(F.sum(axis=0)).astype(np.float64)

    def ratio(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    def features(d, k):
        """all units at day d, assuming k days of reporting have elapsed."""
        h = d - MATURITY
        if h < 0:
            return None
        vis = Y[:, d, : k + 1].sum(axis=1).astype(np.float64)
        c_glob = float(ratio(Vs[k][:, h].sum(), Fc[h]))
        c_unit = ratio(Vs[k][:, h], Fc_u[:, h])
        c_unit = np.clip(np.where(np.isfinite(c_unit), c_unit, c_glob), 0.05, 1.0)
        c_glob = max(min(c_glob if np.isfinite(c_glob) else 1.0, 1.0), 0.05)
        date = day0 + pd.Timedelta(days=int(d))
        f = np.column_stack([
            vis, np.full(U, c_glob), c_unit,
            vis / c_glob, vis / c_unit,
            np.full(U, vis.sum()), np.full(U, date.dayofweek),
            np.full(U, date.month), np.full(U, int(date.dayofweek >= 5)),
            np.full(U, k),
        ])
        return f

    cols = ["vis", "c_glob", "c_unit", "b1", "b3", "city_vis", "dow", "month", "weekend", "lag"]

    tr_days = np.array([(d - day0).days for d in pd.date_range("2022-01-01", "2023-06-30", freq="D")])
    xs, ys = [], []
    for d in tr_days:
        for k in LAGS:
            f = features(d, k)
            if f is None:
                continue
            xs.append(f)
            ys.append(F[:, d])
    X = np.vstack(xs)
    y = np.concatenate(ys)
    print(f"train matrix {X.shape}")

    model = lgb.LGBMRegressor(objective="poisson", n_estimators=700, learning_rate=0.05,
                              num_leaves=63, min_child_samples=40, subsample=0.85,
                              colsample_bytree=0.85, random_state=20261206, verbose=-1)
    model.fit(pd.DataFrame(X, columns=cols), y)

    te_days = np.array([(d - day0).days for d in pd.date_range("2023-11-28", "2024-11-26", freq="D")])
    te_days = te_days[(te_days + 7) < D]

    rows = []
    for t in te_days:
        h = t - MATURITY
        if h - 14 < 0:
            continue
        g = ratio(F[:, h + 1:h + 8].sum(axis=1), F[:, h - 13:h - 6].sum(axis=1))
        g = np.where(np.isfinite(g), g, np.nan)
        truth = F[:, t + 1:t + 8].sum(axis=1).astype(np.float64)

        vis = np.zeros((U, 7))
        for j, d in enumerate(range(t - 6, t + 1)):
            vis[:, j] = Y[:, d, : (t - d) + 1].sum(axis=1)
        obs_raw = vis.sum(axis=1)

        # naive correction of the last two days
        obs_naive = obs_raw.copy()
        for k in (0, 1):
            d = t - k
            j = 6 - k
            if d - MATURITY < 0:
                continue
            c = ratio(Vs[k][:, d - MATURITY], Fc_u[:, d - MATURITY])
            c = np.clip(np.where(np.isfinite(c), c, 1.0), 0.05, 1.0)
            obs_naive += (vis[:, j] / c) - vis[:, j]

        # learned correction: predict the final count of each of the last 7 days
        preds = []
        for j, d in enumerate(range(t - 6, t + 1)):
            k = t - d
            f = features(d, k)
            preds.append(model.predict(pd.DataFrame(f, columns=cols)))
        # keep the already-mature days as observed; replace only the last 2 days
        obs_gbm = obs_raw.copy()
        for j in (5, 6):
            obs_gbm += preds[j] - vis[:, j]

        for arm, obs in (("raw", obs_raw), ("naive2", obs_naive),
                         ("gbm", obs_gbm), ("oracle", F[:, t - 6:t + 1].sum(axis=1))):
            pred = obs * g
            for u in range(U):
                if not np.isfinite(pred[u]) or truth[u] <= 0:
                    continue
                rows.append((t, arm, units[u], float(truth[u]), float(pred[u])))

    d = pd.DataFrame(rows, columns=["t", "arm", "unit", "truth", "pred"])
    d["abs_err"] = (d["pred"] - d["truth"]).abs()
    d["signed_err"] = d["pred"] - d["truth"]
    d.to_csv(os.path.join(args.out, "joint_forecast_cells.csv"), index=False)
    summ = (d.groupby("arm")
              .agg(n=("abs_err", "size"), mae=("abs_err", "mean"),
                   bias=("signed_err", "mean"), median_ae=("abs_err", "median"))
              .reset_index().sort_values("mae"))
    base = float(summ.loc[summ.arm == "raw", "mae"].iloc[0])
    summ["gain_vs_raw"] = 1 - summ["mae"] / base
    summ.to_csv(os.path.join(args.out, "joint_forecast_metrics.csv"), index=False)
    print(summ.round(4).to_string(index=False))
    with open(os.path.join(args.out, "joint_forecast_summary.json"), "w", encoding="utf-8") as f:
        json.dump({r.arm: {"mae": float(r.mae), "gain_vs_raw": float(r.gain_vs_raw)} for r in summ.itertuples()},
                  f, indent=2)
    print("wrote joint_forecast_cells.csv / joint_forecast_metrics.csv")


if __name__ == "__main__":
    main()
