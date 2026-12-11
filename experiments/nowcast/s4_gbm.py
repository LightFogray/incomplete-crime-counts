"""S4: learned nowcasting baseline (GBM) vs simple completion-rate corrections.

Question the user set: does a *learned* model add anything over the trivial
"divide by the historical completion rate" corrections (B1/B3)?  If not, the
stop rule says: do not build a new network.

Design
------
- unit   : police precinct x day (same as S2), truth>0 cells only for the
           headline table (matching S2), plus an all-cells table.
- lag k  : days since occurrence that are currently visible.
- features use ONLY information available at the snapshot: the visible count
           V_k, completion ratios estimated from data older than `maturity`
           days, calendar terms, and citywide same-day reporting volume.
- train  : 2022-01-01 .. 2023-06-30 (matured)
- test   : 2023-11-28 .. 2024-11-26  (identical to S2 eval window)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
EARLIEST = "2015-01-01"
K_MAX = 30
EVAL_LAGS = [0, 1, 2, 3, 5, 7]
MATURITY = 400


def load():
    df = pd.read_parquet(os.path.join(DATA, "nyc_complaints.parquet"))
    df = df[df["fr_dt"] >= pd.Timestamp(EARLIEST)].copy()
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    df["unit"] = pd.to_numeric(df["pct"], errors="coerce").fillna(-1).astype(int).astype(str)
    return df, day0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maturity", type=int, default=MATURITY)
    ap.add_argument("--out", default=DATA)
    args = ap.parse_args()

    df, day0 = load()
    units = sorted(df["unit"].unique())
    U = len(units)
    snap = df["fr_dt"].max().normalize()
    D = (snap - day0).days + 1
    ui = pd.Categorical(df["unit"], categories=units).codes
    di = df["day"].to_numpy()
    lag = df["lag"].to_numpy()

    # Y[u, d, l] = events occurring on day d in unit u reported after exactly l days
    Y = np.zeros((U, D, K_MAX + 1), dtype=np.int32)
    np.add.at(Y, (ui, di, lag), 1)
    F = Y.sum(axis=2)                                     # final counts (U, D)
    cum = np.cumsum(Y, axis=2)                            # cum[u,d,k] visible within lag<=k
    Vs = {k: np.cumsum(cum[:, :, k], axis=1).astype(np.float64) for k in (0, 1, 2, 3, 5, 7, K_MAX)}
    Fc = np.cumsum(F.sum(axis=0)).astype(np.float64)
    Fc_u = np.cumsum(F, axis=1).astype(np.float64)

    def ratio(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    tr0, tr1 = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-06-30")
    te0, te1 = pd.Timestamp("2023-11-28"), pd.Timestamp("2024-11-26")
    tr_days = np.array([(d - day0).days for d in pd.date_range(tr0, tr1, freq="D")])
    te_days = np.array([(d - day0).days for d in pd.date_range(te0, te1, freq="D")])

    def build(days, k):
        h = days - args.maturity
        ok = h >= 0
        days, h = days[ok], h[ok]
        y = Y[:, days, : k + 1].sum(axis=2).astype(np.float64)      # (U,T)
        truth = F[:, days]
        c_glob = ratio(Vs[k][:, h].sum(axis=0), Fc[h])              # (T,)
        c_unit = ratio(Vs[k][:, h], Fc_u[:, h])                     # (U,T)
        cy = Vs[k][:, days].sum(axis=0)                             # citywide visible that day
        rows = []
        for ti, t in enumerate(days):
            d = day0 + pd.Timedelta(days=int(t))
            for u in range(U):
                rows.append((
                    u, t, int(y[u, ti]), float(truth[u, ti]),
                    float(c_glob[ti]), float(c_unit[u, ti]),
                    int(y[u, ti] / c_glob[ti]) if c_glob[ti] > 0 else 0,
                    int(y[u, ti] / c_unit[u, ti]) if c_unit[u, ti] > 0 else 0,
                    float(cy[ti]), d.dayofweek, d.month, int(d.dayofweek >= 5),
                ))
        return pd.DataFrame(rows, columns=[
            "u", "t", "vis", "truth", "c_glob", "c_unit", "b1", "b3",
            "city_vis", "dow", "month", "weekend"])

    frames = []
    for k in EVAL_LAGS:
        a = build(tr_days, k).assign(lag=k, split="train")
        b = build(te_days, k).assign(lag=k, split="test")
        frames.append(pd.concat([a, b], ignore_index=True))
    d = pd.concat(frames, ignore_index=True)

    d = d.dropna(subset=["c_glob", "c_unit"])
    d["c_glob"] = d["c_glob"].clip(0.05, 1.0)
    d["c_unit"] = d["c_unit"].clip(0.05, 1.0)
    d["ratio_b1"] = d["b1"] / np.maximum(d["truth"], 1)
    d["ratio_b3"] = d["b3"] / np.maximum(d["truth"], 1)

    feats = ["vis", "c_glob", "c_unit", "b1", "b3", "city_vis", "dow", "month", "weekend", "lag"]
    tr = d[d.split == "train"]
    te = d[d.split == "test"]
    print(f"train {len(tr)} rows / test {len(te)} rows, lags {EVAL_LAGS}")

    model = lgb.LGBMRegressor(
        objective="poisson", n_estimators=600, learning_rate=0.05,
        num_leaves=63, min_child_samples=60, subsample=0.8,
        colsample_bytree=0.8, random_state=20261205, verbose=-1,
    )
    model.fit(tr[feats], tr["truth"])
    te = te.copy()
    te["gbm"] = model.predict(te[feats])

    def mae(pred):
        return np.abs(pred - te["truth"]).mean()

    out = []
    for k in EVAL_LAGS:
        s = te[te.lag == k]
        pos = s[s.truth > 0]
        for name, col in [("B0", "vis"), ("B1", "b1"), ("B3", "b3"), ("GBM", "gbm")]:
            out.append(dict(
                lag=k, est=name, n_pos=len(pos),
                mae_pos=float(np.abs(pos[col] - pos["truth"]).mean()),
                mape_pos=float((np.abs(pos[col] - pos["truth"]) / pos["truth"]).mean()),
                bias_pos=float((pos[col] - pos["truth"]).mean()),
                mae_all=float(np.abs(s[col] - s["truth"]).mean()),
            ))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(args.out, "gbm_metrics.csv"), index=False)

    piv = res.pivot(index="lag", columns="est", values="mae_pos")
    piv["gbm_gain_vs_B3"] = 1 - piv["GBM"] / piv["B3"]
    print(piv.round(3).to_string())

    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    print("\nfeature importance:")
    print(imp.to_string())

    summary = dict(n_train=int(len(tr)), n_test=int(len(te)),
                   mae_pos={str(k): {e: float(v) for e, v in
                                     res[(res.lag == k)].set_index("est")["mae_pos"].items()} for k in EVAL_LAGS},
                   gbm_gain_vs_B3={str(k): float(1 - res[(res.lag == k) & (res.est == "GBM")]["mae_pos"].iloc[0]
                                                 / res[(res.lag == k) & (res.est == "B3")]["mae_pos"].iloc[0])
                                   for k in EVAL_LAGS},
                   feature_importance={k: float(v) for k, v in imp.items()})
    with open(os.path.join(args.out, "gbm_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nwrote gbm_metrics.csv / gbm_summary.json")


if __name__ == "__main__":
    main()
