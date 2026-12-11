"""Share of units whose reconstruction moves, by support.

At fine supports the median leaves most units at their visible count: mean
unreported mass per unit-day is far below the boundary, but its distribution
across units is wide, so a minority of busy units does receive an increment.
Those units are the ones that carry the incidents, which is why the decision
layer can improve while the mean absolute error does not.

Writes data/decision_incidence.csv.
"""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("w13", HERE / "w13_decision_scale.py")
w13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w13)

WINDOW = 1          # the primary window, as everywhere else in the paper
LAG = 0


def shares(df, code, nunit, nd, d_a, d_b):
    F = w13.daily(df, code, nunit, nd, w13.K_MAX)
    V = w13.daily(df, code, nunit, nd, LAG)
    hist = np.ones(nd, bool)
    hist[d_a:d_b + 1] = False

    Vh = V[:, hist].sum(axis=1).astype(float)
    Nh = F[:, hist].sum(axis=1).astype(float)
    p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
    p_city = float(Vh.sum() / max(Nh.sum(), 1.0))

    pcat = pd.Categorical(df["pct"].astype(int))
    pc, pn = np.asarray(pcat.codes), len(pcat.categories)
    cnt = np.zeros((nunit, pn))
    np.add.at(cnt, (code, pc), 1)
    parent = cnt.argmax(axis=1)
    vp = np.bincount(parent, weights=np.nan_to_num(Vh), minlength=pn)
    np_ = np.bincount(parent, weights=Nh, minlength=pn)
    pp = np.divide(vp, np_, out=np.full(pn, np.nan), where=np_ > 0)
    p_par = w13.shrink(pp, np_, p_city, w13.mom_kappa(pp, np_), p_city)[parent]
    p_unit = w13.shrink(p_raw, Nh, p_par, w13.mom_kappa(p_raw, Nh), p_city)

    lam = F[:, hist].mean(axis=1).astype(float)
    mu_day = np.minimum((1.0 - np.clip(p_unit, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
    Vd, Fd = V[:, hist].astype(float), F[:, hist].astype(float)
    phi = float((((Fd - Vd) - mu_day[:, None]) ** 2).mean() / max(mu_day.mean(), 1e-6))

    mu_week = mu_day * 7.0                       # the decision's own time unit
    med = w13.nb_median(mu_week, phi)
    return dict(units=nunit, mu_day=float(mu_day.mean()), mu_week=float(mu_week.mean()),
                phi=phi, share_mu_above_ln2=float((mu_week > np.log(2)).mean()),
                share_units_moving=float((med > 0).mean()))


def main():
    df, day0 = w13.load()
    nd = int(df["day"].max()) + 1
    a, b = w13.WINDOWS[WINDOW]
    d_a = int((pd.Timestamp(a) - day0).days)
    d_b = int((pd.Timestamp(b) - day0).days)

    rows = []
    for size in list(w13.SIZES) + ["precinct"]:
        if size == "precinct":
            pcat = pd.Categorical(df["pct"].astype(int))
            code, nunit = np.asarray(pcat.codes), len(pcat.categories)
        else:
            code, nunit = w13.lattice(df, size)
        r = shares(df, code, nunit, nd, d_a, d_b)
        r["support"] = str(size)
        rows.append(r)

    out = pd.DataFrame(rows)[["support", "units", "mu_day", "mu_week", "phi",
                              "share_mu_above_ln2", "share_units_moving"]]
    out.to_csv(HERE / "data" / "decision_incidence.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
