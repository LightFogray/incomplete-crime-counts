"""S3/S4 -- nowcasting baselines and their evaluation.

Task.  At vintage T (only records with rpt_dt <= T are visible) estimate the
*final* number of recorded incidents that occurred on day d < T.  Estimates are
compared with the final counts of a mature snapshot.

No leakage: every completion ratio used for evaluation day d is estimated only
from days at least MATURITY days older than d, and only from records that would
already have been visible then.

Baselines
  B0  raw observed count
  B1  observed / c(k)                     global completion at lag k
  B2  observed / c_g(k)                   per offence group
  B3  observed / c_{u,g}(k)               per precinct x group, backoff to unit, group, global
  B4  observed / c_{g,dow}(k)             per group x day-of-week, backoff to group
  Oracle  final count (ceiling, not deployable)

Outputs
  nowcast_metrics.csv   per (estimator, lag) MAE / RMSE / bias / MAPE / under-rate
  nowcast_by_unit.csv   per (estimator, lag, unit)
  nowcast_summary.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

K_MAX = 14
EVAL_LAGS = [0, 1, 2, 3, 5, 7]
MATURITY = 400
EARLIEST = "2015-01-01"


def cumulative(a: np.ndarray, axis: int) -> np.ndarray:
    return np.cumsum(a, axis=axis)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/nyc_complaints.parquet")
    ap.add_argument("--out", default="data")
    ap.add_argument("--unit", default="pct", choices=["pct", "boro"])
    ap.add_argument("--group", default="ofns", choices=["ofns", "law_cat_cd"])
    ap.add_argument("--top-groups", type=int, default=10)
    ap.add_argument("--start", default=None)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--maturity", type=int, default=MATURITY)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_parquet(args.parquet)
    df = df[df["fr_dt"].notna() & df["rpt_dt"].notna()].copy()
    df["fr_dt"] = pd.to_datetime(df["fr_dt"]).dt.normalize()
    df["rpt_dt"] = pd.to_datetime(df["rpt_dt"]).dt.normalize()
    df = df[df["fr_dt"] >= EARLIEST]
    df["delay"] = (df["rpt_dt"] - df["fr_dt"]).dt.days
    df = df[(df["delay"] >= 0) & (df["delay"] <= 3650)].copy()

    if "ofns" not in df.columns:
        df["ofns"] = df["ofns_desc"].fillna("(unknown)")
    if "pct" not in df.columns:
        df["pct"] = df["addr_pct_cd"].astype(str)
    src = df[args.unit]
    df[args.unit] = src.astype("float").fillna(-1).astype(int).astype(str) if str(src.dtype).startswith(("Int","Float","float","int")) else src.astype(str)
    big = df[args.group].value_counts().head(args.top_groups).index
    df["grp"] = np.where(df[args.group].isin(big), df[args.group], "(other)")

    snap = df["rpt_dt"].max()
    max_day = df["fr_dt"].max()
    units = sorted(df[args.unit].unique())
    groups = sorted(df["grp"].unique())
    day0 = df["fr_dt"].min()
    ndays = (max_day - day0).days + 1
    ui = df[args.unit].map({u: i for i, u in enumerate(units)}).to_numpy()
    gi = df["grp"].map({g: i for i, g in enumerate(groups)}).to_numpy()
    di = (df["fr_dt"] - day0).dt.days.to_numpy()
    lag = df["delay"].to_numpy()
    dow = df["fr_dt"].dt.dayofweek.to_numpy()

    U, G, D, L = len(units), len(groups), ndays, K_MAX + 1
    Y = np.zeros((U, D, L), dtype=np.int32)
    F = np.zeros((U, D), dtype=np.int32)
    Yg = np.zeros((U, G, D, L), dtype=np.int32)
    Fg = np.zeros((U, G, D), dtype=np.int32)
    Ygd = np.zeros((G, 7, D, L), dtype=np.int32)
    Fgd = np.zeros((G, 7, D), dtype=np.int32)
    np.add.at(F, (ui, di), 1)
    np.add.at(Fg, (ui, gi, di), 1)
    np.add.at(Fgd, (gi, dow, di), 1)
    keep = lag <= K_MAX
    np.add.at(Y, (ui[keep], di[keep], lag[keep]), 1)
    np.add.at(Yg, (ui[keep], gi[keep], di[keep], lag[keep]), 1)
    np.add.at(Ygd, (gi[keep], dow[keep], di[keep], lag[keep]), 1)

    MAT = args.maturity
    last_eval = snap - pd.Timedelta(days=MAT)
    first_eval = pd.Timestamp(args.start) if args.start else last_eval - pd.Timedelta(days=args.days - 1)
    eval_days = pd.date_range(first_eval, last_eval, freq="D")
    t_eval = np.array([(d - day0).days for d in eval_days])
    print(f"units={U} groups={G} days={D} snap={snap.date()} eval={eval_days[0].date()}..{eval_days[-1].date()}"
          f" ({len(eval_days)} days) mat={MAT}")

    # ---- cumulative visibility -------------------------------------------
    Vs = {}
    for k in EVAL_LAGS + [K_MAX]:
        Vs[k] = np.cumsum(Y[:, :, : k + 1].sum(axis=2), axis=1).astype(np.float64)  # (U, D)
    Vs_g = {k: np.cumsum(Yg[:, :, :, : k + 1].sum(axis=3), axis=2).astype(np.float64) for k in EVAL_LAGS}
    Vs_gd = {k: np.cumsum(Ygd[:, :, :, : k + 1].sum(axis=3), axis=2).astype(np.float64) for k in EVAL_LAGS}
    Fc = np.cumsum(F.sum(axis=0)).astype(np.float64)          # (D,)
    Fc_u = np.cumsum(F, axis=1).astype(np.float64)            # (U, D)
    Fc_g = np.cumsum(Fg, axis=2).astype(np.float64)           # (U, G, D)
    Fc_gd = np.cumsum(Fgd, axis=2).astype(np.float64)         # (G, 7, D)

    def ratio(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(den > 0, num / den, np.nan)
        return r

    rows = []
    by_unit = []
    for k in EVAL_LAGS:
        V = Y[:, t_eval, : k + 1].sum(axis=2).astype(np.float64)   # (U, T) 逐日可见量（非累计）
        Vcum = Vs[k]
        Vg = Yg[:, :, t_eval, : k + 1].sum(axis=3).astype(np.float64)   # (U, G, T)
        Vgd = Ygd[:, :, t_eval, : k + 1].sum(axis=3).astype(np.float64)   # (G, 7, T)
        truth = F[:, t_eval]            # (U, T)
        t_hist = t_eval - MAT       # index of the history cutoff for each eval day
        bad = t_hist < 0
        if bad.any():
            print(f"  lag {k}: dropping {bad.sum()} eval days without mature history")
        for j, t in enumerate(t_eval):
            h = t - MAT
            if h < 0:
                continue
            c_glob = ratio(Vs[k][:, h].sum(), Fc[h])
            c_unit = ratio(Vcum[:, h], Fc_u[:, h])                      # (U,)
            c_ug = ratio(Vs_g[k][:, :, h], Fc_g[:, :, h])               # (U, G)
            c_g = ratio(Vs_g[k][:, :, h].sum(axis=0), Fc_g[:, :, h].sum(axis=0))   # (G,)
            c_gd = ratio(Vs_gd[k][:, :, h], Fc_gd[:, :, h])             # (G, 7)
            d_idx = eval_days[j].dayofweek
            for u in range(U):
                f = truth[u, j]
                if f == 0:
                    continue
                y = V[u, j]
                est_b0 = float(y)
                est_b1 = float(y / c_glob) if c_glob > 0 else np.nan
                # B2: mix the cell's own group composition through group ratios
                yg = Vg[u, :, j]
                if yg.sum() > 0:
                    cg_eff = np.where(np.isfinite(c_g) & (c_g > 0), c_g, c_glob)
                    est_b2 = float((yg / cg_eff).sum())
                else:
                    est_b2 = est_b1
                cu = c_unit[u]
                est_b3 = float(y / cu) if np.isfinite(cu) and cu > 0 else est_b1
                # B4: group x day-of-week
                if yg.sum() > 0:
                    cgd = c_gd[:, d_idx]
                    cgd_eff = np.where(np.isfinite(cgd) & (cgd > 0), cgd, cg_eff)
                    est_b4 = float((yg / cgd_eff).sum())
                else:
                    est_b4 = est_b2
                for name, v in (("B0", est_b0), ("B1", est_b1), ("B2", est_b2), ("B3", est_b3), ("B4", est_b4)):
                    rows.append({"lag": k, "day": eval_days[j].date(), "unit": units[u], "est": name,
                                 "value": v, "truth": int(f)})
                    by_unit.append({"lag": k, "unit": units[u], "est": name, "value": v, "truth": int(f)})

    cd = pd.DataFrame(rows)
    cd.to_csv(os.path.join(args.out, "nowcast_cells.csv"), index=False)
    m = (
        cd.dropna(subset=["value"])
        .groupby(["est", "lag"])
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "mae": float((g["value"] - g["truth"]).abs().mean()),
                    "rmse": float(np.sqrt(((g["value"] - g["truth"]) ** 2).mean())),
                    "bias": float((g["value"] - g["truth"]).mean()),
                    "mape": float(((g["value"] - g["truth"]).abs() / g["truth"]).mean()),
                    "under_rate": float((g["value"] < g["truth"]).mean()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    m.to_csv(os.path.join(args.out, "nowcast_metrics.csv"), index=False)
    bu = pd.DataFrame(by_unit)
    bu.groupby(["est", "lag", "unit"]).apply(
        lambda g: pd.Series({"mae": float((g["value"] - g["truth"]).abs().mean()), "n": len(g)}),
        include_groups=False,
    ).reset_index().to_csv(os.path.join(args.out, "nowcast_by_unit.csv"), index=False)

    summary = {
        "unit": args.unit,
        "group": args.group,
        "snap": str(snap.date()),
        "eval_days": [str(eval_days[0].date()), str(eval_days[-1].date())],
        "n_cells": int(len(cd)),
        "mae_by_lag": {
            str(k): {e: float(m[(m["est"] == e) & (m["lag"] == k)]["mae"].iloc[0]) for e in ("B0", "B1", "B2", "B3", "B4")}
            for k in EVAL_LAGS
        },
    }
    with open(os.path.join(args.out, "nowcast_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(m.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
