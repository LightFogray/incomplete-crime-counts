"""Leave-one-borough-out refit, grid support, lag 0, main window.

The city-wide share and the dispersion are recomputed with one borough removed,
then the held-out borough is scored with those refitted parameters.  If the
main-window result for a borough depended on its own contribution to the city
parameters, these numbers would differ from the full-fit numbers.

  full fit   : p_city, phi estimated on every borough
  LOO fit    : p_city, phi estimated with the scored borough removed
"""
import os

import numpy as np
import pandas as pd

import w_all as W

OUT = os.path.join(W.HERE, "data")
WINDOW = W.WINDOWS[1]


def main():
    df = pd.read_parquet(W.SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon", "boro_nm"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= W.K_MAX)].copy()
    df = df[df["pct"].notna()].copy()
    df["cell"] = (np.floor(df["lat"] / W.CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / W.CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].astype(int).astype(str)

    all_days = int(df["day"].max()) + 1
    a, b = WINDOW
    ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
    ed = ed[(ed >= 0) & (ed < all_days)]
    hd = np.setdiff1d(np.arange(all_days), ed)

    cells = pd.Index(sorted(df["cell"].unique()))
    ccode = pd.Categorical(df["cell"], categories=cells).codes
    day = df["day"].to_numpy()
    Fall = np.zeros((len(cells), all_days))
    V0 = np.zeros((len(cells), all_days))
    np.add.at(Fall, (ccode, day), 1.0)
    m0 = (df["lag"].to_numpy() == 0)
    np.add.at(V0, (ccode[m0], day[m0]), 1.0)

    puniq = pd.Index(sorted(df["pct_s"].unique()))
    pcode = pd.Categorical(df["pct_s"], categories=puniq).codes
    parent = (pd.Series(pcode).groupby(ccode).agg(lambda s: s.value_counts().index[0])
              .reindex(range(len(cells))).fillna(0).astype(int).to_numpy())

    boro = df["boro_nm"].fillna("NA").to_numpy()
    buniq = sorted(pd.unique(boro))
    bcode = pd.Categorical(boro, categories=buniq).codes
    bof = (pd.Series(bcode).groupby(ccode).agg(lambda s: s.value_counts().index[0])
           .reindex(range(len(cells))).fillna(-1).astype(int).to_numpy())
    bname = np.where(bof >= 0, np.array(buniq, dtype=object)[np.maximum(bof, 0)], None)

    Vh = V0[:, hd].sum(axis=1)
    Nh = Fall[:, hd].sum(axis=1)
    lam = Nh / max(len(hd), 1)
    Ve = V0[:, ed]
    Fe = Fall[:, ed]

    def fit(mask_units):
        m = mask_units
        vp = np.bincount(parent[m], weights=Vh[m], minlength=len(puniq))
        np_ = np.bincount(parent[m], weights=Nh[m], minlength=len(puniq))
        p_city = float(Vh[m].sum() / max(Nh[m].sum(), 1.0))
        pp = np.divide(vp, np_, out=np.full(len(puniq), np.nan), where=np_ > 0)
        p_par = W.shrink(pp, np_, p_city, W.mom_kappa(pp, np_), p_city)[parent]
        p_raw = np.divide(Vh, Nh, out=np.full(len(Vh), np.nan), where=Nh > 0)
        p_unit = W.shrink(p_raw, Nh, p_par, W.mom_kappa(p_raw[m], Nh[m]), p_city)
        mu = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
        resid = (Fall[:, hd] - V0[:, hd]) - mu[:, None]
        phi = float((resid[m] ** 2).mean() / max(mu[m].mean(), 1e-6))
        return mu, phi, p_city

    full_mask = np.ones(len(cells), bool)
    mu_f, phi_f, pc_f = fit(full_mask)

    rows = []
    for bn in buniq:
        held = bname == bn
        if held.sum() == 0:
            continue
        mu_l, phi_l, pc_l = fit(~held)
        full = float(np.abs(Ve[held] + W.nb_median(mu_f, phi_f)[held, None] - Fe[held]).mean())
        loo = float(np.abs(Ve[held] + W.nb_median(mu_l, phi_l)[held, None] - Fe[held]).mean())
        rows.append(dict(borough=bn, cells=int(held.sum()), p_city_full=pc_f,
                         p_city_loo=pc_l, phi_full=phi_f, phi_loo=phi_l,
                         mae_full=full, mae_loo=loo,
                         rel_change_pct=100.0 * (loo - full) / max(full, 1e-9)))
        print(f"{bn:<14} cells={held.sum():>5}  full={full:.4f}  loo={loo:.4f}  "
              f"change={rows[-1]['rel_change_pct']:+.2f}%  dp={pc_l-pc_f:+.5f}  "
              f"dphi={phi_l-phi_f:+.4f}")

    full_all = float(np.abs(Ve + W.nb_median(mu_f, phi_f)[:, None] - Fe).mean())
    loo_cell = float(np.abs(Ve + W.nb_median(mu_f, phi_f)[:, None] - Fe).mean())
    print(f"\nall cells (full fit) MAE = {full_all:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "loo_boro.csv"), index=False)


if __name__ == "__main__":
    main()
