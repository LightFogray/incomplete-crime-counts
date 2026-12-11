"""Crime-type sensitivity: does the sign of the division depend on what is counted?

The same pipeline as the main tables, run separately on three offence groups at
lag 0 in the main window.  Groups are formed from the offence description by
keyword, which is crude but transparent and auditable.
"""
import os

import numpy as np
import pandas as pd

import w_all as W

OUT = os.path.join(W.HERE, "data")
WINDOW = W.WINDOWS[1]
VIOLENT = ("MURDER", "HOMICIDE", "RAPE", "ROBBERY", "ASSAULT", "WEAPON", "KIDNAP")
PROPERTY = ("LARCENY", "BURGLARY", "THEFT", "ARSON", "STOLEN", "TRESPASS")


def group(name):
    u = name.upper()
    if any(k in u for k in VIOLENT):
        return "violent"
    if any(k in u for k in PROPERTY):
        return "property"
    return "other"


def run(df, day0, ed, hd, all_days, support):
    uniq = pd.Index(sorted(df[support].unique()))
    codes = pd.Categorical(df[support], categories=uniq).codes
    day = df["day"].to_numpy()
    lag = df["lag"].to_numpy()
    Fall = np.zeros((len(uniq), all_days))
    V0 = np.zeros((len(uniq), all_days))
    np.add.at(Fall, (codes, day), 1.0)
    m0 = lag == 0
    np.add.at(V0, (codes[m0], day[m0]), 1.0)

    Vh = V0[:, hd].sum(axis=1)
    Nh = Fall[:, hd].sum(axis=1)
    lam = Nh / max(len(hd), 1)
    Ve = V0[:, ed]
    Fe = Fall[:, ed]

    if support == "cell":
        puniq = pd.Index(sorted(df["pct_s"].unique()))
        pcode = pd.Categorical(df["pct_s"], categories=puniq).codes
        parent = (pd.Series(pcode).groupby(codes).agg(lambda s: s.value_counts().index[0])
                  .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())
    else:
        puniq = pd.Index(["-"])
        parent = np.zeros(len(uniq), int)

    vp = np.bincount(parent, weights=Vh, minlength=len(puniq))
    np_ = np.bincount(parent, weights=Nh, minlength=len(puniq))
    p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
    pp = np.divide(vp, np_, out=np.full(len(puniq), np.nan), where=np_ > 0)
    p_par = W.shrink(pp, np_, p_city, W.mom_kappa(pp, np_), p_city)[parent]
    p_raw = np.divide(Vh, Nh, out=np.full(len(Vh), np.nan), where=Nh > 0)
    p_unit = W.shrink(p_raw, Nh, p_par, W.mom_kappa(p_raw, Nh), p_city)
    mu_u = (1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam
    resid = (Fall[:, hd] - V0[:, hd]) - mu_u[:, None]
    phi = float((resid ** 2).mean() / max(mu_u.mean(), 1e-6))
    mu = np.minimum(mu_u, 3.0 * lam + 3.0)

    base = np.abs(Ve - Fe).mean()
    div = np.abs(Ve / max(p_city, 1e-6) - Fe).mean()
    med = np.abs(Ve + W.nb_median(mu, phi)[:, None] - Fe).mean()
    return dict(units=len(uniq), mu=float(mu.mean()), p=float(p_unit.mean()), phi=phi,
                raw=float(base), division=float(div), median=float(med),
                div_pct=100.0 * (div / base - 1.0), med_pct=100.0 * (med / base - 1.0))


def main():
    df = pd.read_parquet(W.SRC, columns=["fr_dt", "rpt_dt", "ofns_desc", "pct",
                                         "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= W.K_MAX)].copy()
    df = df[df["pct"].notna()].copy()
    df["cell"] = (np.floor(df["lat"] / W.CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / W.CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].astype(int).astype(str)
    df["grp"] = df["ofns_desc"].map(group)

    all_days = int(df["day"].max()) + 1
    a, b = WINDOW
    ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
    ed = ed[(ed >= 0) & (ed < all_days)]
    hd = np.setdiff1d(np.arange(all_days), ed)

    rows = []
    for g, sub in df.groupby("grp"):
        for support, label in (("pct_s", "precinct"), ("cell", "grid")):
            if sub[support].nunique() < 5:
                continue
            r = run(sub, day0, ed, hd, all_days, support)
            r.update(group=g, support=label, n=len(sub))
            rows.append(r)
            print(f"{g:<9} {label:<9} units={r['units']:>5} mu={r['mu']:.2f} "
                  f"p={r['p']:.3f} raw={r['raw']:.4f} div={r['div_pct']:+.1f}% "
                  f"med={r['med_pct']:+.1f}%")

    r = run(df, day0, ed, hd, all_days, "pct_s")
    r.update(group="all", support="precinct", n=len(df))
    rows.append(r)
    print(f"{'all':<9} {'precinct':<9} units={r['units']:>5} mu={r['mu']:.2f} "
          f"p={r['p']:.3f} raw={r['raw']:.4f} div={r['div_pct']:+.1f}% "
          f"med={r['med_pct']:+.1f}%")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "offense_split.csv"), index=False)


if __name__ == "__main__":
    main()
