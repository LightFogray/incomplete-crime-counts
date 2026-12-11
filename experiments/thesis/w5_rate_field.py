"""W5: is the fine-resolution failure of the completion-rate correction a
variance problem?

Naive correction divides the visible count by a per-unit completion rate
p = visible / final, estimated from history.  At precinct level (79 units,
~20 events/day) that removes most of the undercount.  At 0.01 deg cells
(945 units, ~1.6 events/day) it made things *worse* (grid MAE 0.439 -> 0.461).

Hypothesis: the cell-level rate is a small-sample estimate whose noise is
amplified by the division.  Fix: treat the completion rate as a *field* and
estimate it by partial pooling, cell -> precinct -> city, with the shrinkage
strength kappa set by a method-of-moments bias-variance match:

    tau2   = max( var_obs(p_raw) - mean_binom_var, 0 )
    kappa  = pbar (1 - pbar) / tau2 - 1
    p_EB_i = (n_i p_raw_i + kappa p_parent) / (n_i + kappa)

Rates are estimated on history only (days strictly before the evaluation
window), so the evaluation is out-of-sample in time.

Frozen decision criterion (pre-registered before the run):
    grid lag-0 MAE must fall BELOW the raw visible-count baseline (0.4392),
    not merely below the naive rate correction.  Otherwise: fine resolution
    is not correctable by rate estimation, and the paper falls back to a
    measurement contribution.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

CELL = 0.01
K_MAX = 30
EVAL_START = pd.Timestamp("2023-11-28")
EVAL_END = pd.Timestamp("2024-11-26")
LAGS = (0, 1, 3, 7)


def mom_kappa(p_raw, n):
    """Method-of-moments shrinkage strength for a set of binomial rates."""
    ok = np.isfinite(p_raw) & (n > 0)
    if ok.sum() < 5:
        return 0.0, 0.0
    p = np.clip(p_raw[ok], 0.0, 1.0)
    nn = n[ok].astype(float)
    w = nn / nn.sum()
    pbar = float((w * p).sum())
    var_obs = float((w * (p - pbar) ** 2).sum())
    var_bin = float((p * (1.0 - p)).sum() / nn.sum())
    tau2 = max(var_obs - var_bin, 0.0)
    if tau2 <= 1e-12:
        return float("inf"), 0.0          # total pooling
    kappa = pbar * (1.0 - pbar) / tau2 - 1.0
    return float(max(kappa, 0.0)), tau2


def shrink(p_raw, n, p_parent, kappa):
    """Empirical-Bayes shrink of each unit rate toward the parent rate."""
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_parent)
    if not np.isfinite(kappa):
        return np.full_like(p_raw, p_parent)
    return (n * p_raw + kappa * p_parent) / (n + kappa)


def build(df, unit):
    codes, uniq = pd.factorize(df[unit])
    C, D = len(uniq), int(df["day"].max()) + 1
    Y = np.zeros((C, D, K_MAX + 1), dtype=np.int16)
    np.add.at(Y, (codes, df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    return Y, uniq


def evaluate(Y, parent_codes, eval_days, hist_days, label):
    """Return per-lag MAE for raw / global-rate / unit-rate / EB."""
    F = Y.sum(axis=2)
    rows = []
    kappas = {}
    for k in LAGS:
        Vh = Y[:, hist_days, : k + 1].sum(axis=2).sum(axis=1).astype(float)
        Nh = F[:, hist_days].sum(axis=1).astype(float)
        p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)

        v_city = Vh.sum() / max(Nh.sum(), 1.0)
        p_city = float(v_city)

        # level 1: parent units (city for precinct res; precinct for grid res)
        p_par_raw = np.full(len(Vh), p_city)
        n_par = np.zeros(len(Vh))
        if parent_codes is not None:
            npar = int(parent_codes.max()) + 1
            vp = np.bincount(parent_codes, weights=Vh, minlength=npar)
            np_ = np.bincount(parent_codes, weights=Nh, minlength=npar)
            pp = np.divide(vp, np_, out=np.full(npar, np.nan), where=np_ > 0)
            k_par, tau_par = mom_kappa(pp, np_)
            p_par_shr = shrink(pp, np_, p_city, k_par)
            p_par_raw = p_par_shr[parent_codes]
            n_par = np_[parent_codes]
            kappas[f"k{k}_parent"] = k_par

        k_unit, tau_unit = mom_kappa(p_raw, Nh)
        kappas[f"k{k}_unit"] = k_unit
        kappas[f"k{k}_unit_tau2"] = tau_unit

        p_unit = shrink(p_raw, Nh, p_par_raw, k_unit)

        V = Y[:, eval_days, : k + 1].sum(axis=2).astype(float)
        Fe = F[:, eval_days].astype(float)

        p_naive = np.where(np.isfinite(p_raw), p_raw, p_par_raw)
        preds = {
            "raw": V,
            "global": V / max(p_city, 1e-6),
            "unit_raw": V / np.maximum(p_naive, 1e-3)[:, None],
            "eb": V / np.maximum(p_unit, 1e-3)[:, None],
        }
        for name, P in preds.items():
            rows.append(dict(res=label, lag=k, est=name, n=int(V.size),
                             mae=float(np.abs(P - Fe).mean()),
                             rmse=float(np.sqrt(((P - Fe) ** 2).mean())),
                             bias=float((P - Fe).mean()),
                             p_city=p_city))
    return rows, kappas


def main():
    df = pd.read_parquet(SRC, columns=[":id", "fr_dt", "rpt_dt", "pct", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))
    df["pct"] = df["pct"].fillna(-1).astype(int)

    all_days = int(df["day"].max()) + 1
    eval_days = np.array([(d - day0).days for d in
                          pd.date_range(EVAL_START, EVAL_END, freq="D")])
    hist_days = np.setdiff1d(np.arange(all_days), eval_days)
    print(f"records {len(df)}  days {all_days}  eval {len(eval_days)}  hist {len(hist_days)}")

    rows = []
    info = {}

    Yp, pcts = build(df, "pct")
    r, kap = evaluate(Yp, None, eval_days, hist_days, "precinct")
    rows += r
    info["precinct"] = dict(units=int(len(pcts)), kappas=kap)

    Yg, cells = build(df, "cell")
    _, pct_uniq = pd.factorize(df["pct"])
    pcode = pd.Categorical(df["pct"], categories=pct_uniq).codes
    ccode = pd.Categorical(df["cell"], categories=cells).codes
    # parent precinct of each cell = modal precinct of that cell's events
    cell_pct = (pd.Series(pcode).groupby(ccode)
                .agg(lambda s: s.value_counts().index[0])
                .reindex(range(len(cells))).fillna(0).astype(int).to_numpy())
    r, kap = evaluate(Yg, cell_pct, eval_days, hist_days, "grid")
    rows += r
    info["grid"] = dict(units=int(len(cells)), kappas=kap)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "w5_metrics.csv"), index=False)
    info["table"] = rows
    with open(os.path.join(OUT, "w5_rate_field.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)

    for res in ("precinct", "grid"):
        print(f"\n== {res}")
        sub = out[out.res == res]
        piv = sub.pivot(index="lag", columns="est", values="mae").round(4)
        print(piv.to_string())
        print("kappas:", {k: (round(v, 3) if np.isfinite(v) else "inf")
                          for k, v in info[res]["kappas"].items()})


if __name__ == "__main__":
    main()
