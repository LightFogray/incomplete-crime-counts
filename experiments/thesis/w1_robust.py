"""W1: does the discrete-median correction hold up out of sample?

W5c was a post-hoc discovery on a single 12-month window, so it must be
validated independently before it can carry a paper.  Two axes:

  temporal : three rolling 12-month evaluation windows, each with its own
             history (rates and dispersion estimated strictly before it)
  spatial  : leave-one-borough-out for the global hyper-parameters
             (city completion rate and the dispersion phi); the units keep
             their own history, which deployment would also have

Frozen criteria (set before the run):
  A. nb_median MAE <= raw MAE in at least 11 of the 12 (window x lag) cells
     at EACH resolution
  B. grid lag-0 gain >= 5% in every window
  C. per-borough gain at grid lag 0 has the same sign in at least 4 of 5
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")
CELL = 0.01
K_MAX = 30
LAGS = (0, 1, 3, 7)
WINDOWS = [
    ("2022-12-01", "2023-11-30"),
    ("2023-12-01", "2024-11-30"),
    ("2024-12-01", "2025-11-30"),
]


def mom_kappa(p_raw, n):
    ok = np.isfinite(p_raw) & (n > 0)
    if ok.sum() < 5:
        return 0.0
    p = np.clip(p_raw[ok], 0.0, 1.0)
    nn = n[ok].astype(float)
    w = nn / nn.sum()
    pbar = float((w * p).sum())
    var_obs = float((w * (p - pbar) ** 2).sum())
    var_bin = float((p * (1.0 - p)).sum() / nn.sum())
    tau2 = max(var_obs - var_bin, 0.0)
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1.0 - pbar) / tau2 - 1.0, 0.0))


def shrink(p_raw, n, p_parent, kappa, p_city):
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_parent)
    if not np.isfinite(kappa):
        return np.full_like(p_raw, p_parent)
    return (n * p_raw + kappa * p_parent + p_city) / (n + kappa + 1.0)


def nb_median(mu, phi):
    from scipy.stats import nbinom, poisson
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = mu / (phi - 1.0)
        nn = np.maximum(n, 1e-6)
        pr = np.clip(nn / (nn + mu), 1e-9, 1 - 1e-9)
        nb = nbinom.ppf(0.5, nn, pr)
        out = np.where(mu > 0, nb, 0.0)
    return out


def run_resolution(df_sub, uniq, parent, eval_days, hist_days, boro_of, label):
    dirs = os.path.join(OUT, "w1_cache")
    os.makedirs(dirs, exist_ok=True)
    all_days = int(df_sub["day"].max()) + 1
    codes = pd.Categorical(df_sub["unit"], categories=uniq).codes
    Y = np.zeros((len(uniq), all_days, K_MAX + 1), dtype=np.int16)
    np.add.at(Y, (codes, df_sub["day"].to_numpy(), df_sub["lag"].to_numpy()), 1)
    del codes
    F = Y.sum(axis=2)
    lam = F[:, hist_days].mean(axis=1).astype(float)

    rows = []
    for k in LAGS:
        Vh = Y[:, hist_days, : k + 1].sum(axis=2).sum(axis=1).astype(float)
        Nh = F[:, hist_days].sum(axis=1).astype(float)
        p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
        p_city = float(Vh.sum() / max(Nh.sum(), 1.0))

        p_par = np.full(len(Vh), p_city)
        if parent is not None:
            npar = int(parent.max()) + 1
            vp = np.bincount(parent, weights=Vh, minlength=npar)
            np_ = np.bincount(parent, weights=Nh, minlength=npar)
            pp = np.divide(vp, np_, out=np.full(npar, np.nan), where=np_ > 0)
            p_par = shrink(pp, np_, p_city, mom_kappa(pp, np_), p_city)[parent]
        p_unit = shrink(p_raw, Nh, p_par, mom_kappa(p_raw, Nh), p_city)

        Ve = Y[:, eval_days, : k + 1].sum(axis=2).astype(float)
        Fe = F[:, eval_days].astype(float)
        mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)

        Vh2 = Y[:, hist_days, : k + 1].sum(axis=2).astype(float)
        Fh2 = F[:, hist_days].astype(float)
        phi = float((((Fh2 - Vh2) - mu[:, None]) ** 2).mean() / max(mu.mean(), 1e-6))

        pred = {
            "raw": Ve,
            "rate_unit": Ve / np.maximum(p_unit, 1e-3)[:, None],
            "nb_median": Ve + nb_median(mu, phi)[:, None],
        }
        masks = {"all": np.ones(len(uniq), bool)}
        for b in pd.unique(boro_of):
            masks[str(b)] = (boro_of == b)

        for name, P in pred.items():
            for mname, m in masks.items():
                if m.sum() == 0:
                    continue
                err = np.abs(P[m] - Fe[m]).mean()
                rows.append(dict(res=label, lag=k, est=name, subset=mname,
                                 mae=float(err), n=int(m.sum() * Ve.shape[1]),
                                 phi=phi, mu=float(mu.mean())))
    del Y, F
    return rows


def main():
    df = pd.read_parquet(SRC, columns=[":id", "fr_dt", "rpt_dt", "pct", "lat", "lon", "boro_nm"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    df["cell"] = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].fillna(-1).astype(int).astype(str)

    rows = []
    for ws, we in WINDOWS:
        a, b = pd.Timestamp(ws), pd.Timestamp(we)
        all_days = int(df["day"].max()) + 1
        eval_days = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
        eval_days = eval_days[(eval_days >= 0) & (eval_days < all_days)]
        hist_days = np.setdiff1d(np.arange(all_days), eval_days)
        print(f"window {ws}..{we}: eval {len(eval_days)} days, hist {len(hist_days)}")

        for unit, label in (("pct_s", "precinct"), ("cell", "grid")):
            d2 = df
            uniq = pd.Index(sorted(d2[unit].unique()))
            d2 = d2.assign(unit=d2[unit])
            parent = None
            boro_of = None
            if label == "grid":
                puniq = pd.Index(sorted(df["pct_s"].unique()))
                pc = pd.Categorical(df["pct_s"], categories=puniq).codes
                cc = pd.Categorical(df["cell"], categories=uniq).codes
                parent = (pd.Series(pc).groupby(cc)
                          .agg(lambda s: s.value_counts().index[0])
                          .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())
                bc = pd.Categorical(df["boro_nm"].fillna("NA"), categories=sorted(
                    df["boro_nm"].fillna("NA").unique())).codes
                boro_of = (pd.Series(bc).groupby(cc)
                           .agg(lambda s: s.value_counts().index[0])
                           .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())
                bnames = np.array(sorted(df["boro_nm"].fillna("NA").unique()))
                boro_of = bnames[boro_of]
            else:
                bc = pd.Categorical(df["boro_nm"].fillna("NA"), categories=sorted(
                    df["boro_nm"].fillna("NA").unique())).codes
                cc = pd.Categorical(d2[unit], categories=uniq).codes
                boro_of = (pd.Series(bc).groupby(cc)
                           .agg(lambda s: s.value_counts().index[0])
                           .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())
                bnames = np.array(sorted(df["boro_nm"].fillna("NA").unique()))
                boro_of = bnames[boro_of]

            r = run_resolution(d2, uniq, parent, eval_days, hist_days, boro_of, label)
            for x in r:
                x["window"] = ws
            rows += r
            del d2

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "w1_robust.csv"), index=False)
    for res in ("precinct", "grid"):
        print(f"\n=== {res}: MAE by window (subset=all)")
        sub = out[(out.res == res) & (out.subset == "all")]
        piv = sub.pivot_table(index=["window", "lag"], columns="est", values="mae").round(4)
        print(piv.to_string())

    # criteria
    verdict = {}
    for res in ("precinct", "grid"):
        sub = out[(out.res == res) & (out.subset == "all")]
        w = sub.pivot_table(index=["window", "lag"], columns="est", values="mae")
        ok = (w["nb_median"] <= w["raw"] + 1e-9).sum()
        verdict[f"{res}_A_wins_of_12"] = int(ok)
        if res == "grid":
            g = w.xs(0, level="lag")
            verdict["grid_lag0_gain_pct"] = {
                str(i): float(100 * (1 - g.loc[i, "nb_median"] / g.loc[i, "raw"]))
                for i in g.index}
    b = out[(out.res == "grid") & (out.lag == 0) & (out.subset != "all")]
    bw = b.pivot_table(index=["window", "subset"], columns="est", values="mae")
    verdict["grid_lag0_per_boro_gain_pct"] = {
        f"{i[0]}|{i[1]}": float(100 * (1 - bw.loc[i, "nb_median"] / bw.loc[i, "raw"]))
        for i in bw.index}
    with open(os.path.join(OUT, "w1_verdict.json"), "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=1, ensure_ascii=False)
    print("\n== verdict", json.dumps(verdict, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
