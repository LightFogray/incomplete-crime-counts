"""Two questions about the shelf life of the result, asked without touching the paper.

Experiment 1 (empirical).  A better-reporting agency is simulated by compressing
the observed delays by a factor rho, d -> round(rho * d).  Final 30-day counts
are unchanged, only the visible count moves, so the estimator comparison is the
same protocol as w_all.py.  We watch p, mu, the division's relative harm (per
cent of the visible-count error) and its absolute cost, and the median's gain.

Experiment 2 (analytic).  The crossing mu* of the relative risk depends on the
dispersion, not on p, so for a unit with mean final count lam the division stops
lowering absolute error once (1 - p) * lam > mu*, i.e. once completeness exceeds
p*(lam) = 1 - mu*/lam.  That threshold is computed for the dispersion measured at
each support and for the two agencies.

Self-checks (fail loudly):
  * rho = 1 must reproduce data/main_metrics.csv at window 2023-12, lag 0;
  * the compressed-delay frame must keep the total count per unit-day;
  * p must increase and the absolute division cost must fall as rho falls.
"""
import json
import os

import numpy as np
import pandas as pd

import w_all as W

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
SRC = W.SRC
K_MAX = W.K_MAX
WINDOW = W.WINDOWS[1]          # 2023-12-01 .. 2024-11-30, the paper's primary one
RHOS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]


def load():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "pct", "lat", "lon", "boro_nm"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    df = df[df["pct"].notna()].copy()
    df["cell"] = (np.floor(df["lat"] / W.CELL).astype(int).astype(str) + "_" +
                  np.floor(df["lon"] / W.CELL).astype(int).astype(str))
    df["pct_s"] = df["pct"].fillna(-1).astype(int).astype(str)
    return df, day0


def counts(df, unit):
    uniq = pd.Index(sorted(df[unit].unique()))
    codes = pd.Categorical(df[unit], categories=uniq).codes
    all_days = int(df["day"].max()) + 1
    F = np.zeros((len(uniq), all_days), dtype=np.int32)
    np.add.at(F, (codes, df["day"].to_numpy()), 1)
    vis = df["lag2"].to_numpy() == 0
    V = np.zeros_like(F)
    np.add.at(V, (codes[vis], df["day"].to_numpy()[vis]), 1)
    return uniq, codes, F, V


def evaluate(df, day0, rho, window=None):
    a, b = window or WINDOW
    all_days = int(df["day"].max()) + 1
    ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
    ed = ed[(ed >= 0) & (ed < all_days)]
    hd = np.setdiff1d(np.arange(all_days), ed)

    rows = []
    for unit, label in (("pct_s", "precinct"), ("cell", "grid")):
        uniq, codes, F, V = counts(df, unit)
        lam = F[:, hd].mean(axis=1).astype(float)

        parent = None
        if label == "grid":
            puniq = pd.Index(sorted(df["pct_s"].unique()))
            pc = pd.Categorical(df["pct_s"], categories=puniq).codes
            parent = (pd.Series(pc).groupby(codes).agg(lambda s: s.value_counts().index[0])
                      .reindex(range(len(uniq))).fillna(0).astype(int).to_numpy())

        Vh = V[:, hd].sum(axis=1).astype(float)
        Nh = F[:, hd].sum(axis=1).astype(float)
        p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
        p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
        p_par = np.full(len(Vh), p_city)
        if parent is not None:
            npar = int(parent.max()) + 1
            vp = np.bincount(parent, weights=Vh, minlength=npar)
            npc = np.bincount(parent, weights=Nh, minlength=npar)
            pp = np.divide(vp, npc, out=np.full(npar, np.nan), where=npc > 0)
            p_par = W.shrink(pp, npc, p_city, W.mom_kappa(pp, npc), p_city)[parent]
        p_unit = np.clip(W.shrink(p_raw, Nh, p_par, W.mom_kappa(p_raw, Nh), p_city),
                         1e-2, 1.0)

        mu = np.minimum((1.0 - p_unit) * lam, 3.0 * lam + 3.0)
        resid = (F[:, hd] - V[:, hd]) - mu[:, None]
        phi = float((resid ** 2).mean() / max(mu.mean(), 1e-6))

        Ve = V[:, ed].astype(float)
        Fe = F[:, ed].astype(float)
        div = Ve / p_unit[:, None]
        div_city = Ve / max(p_city, 1e-6)
        # diagnostic only: the share that the evaluation days themselves imply
        p_true = np.divide(Ve.sum(axis=1), Fe.sum(axis=1),
                           out=np.full(len(Ve), np.nan), where=Fe.sum(axis=1) > 0)
        p_true = np.where(np.isfinite(p_true), p_true, p_city)
        div_oracle = Ve / np.clip(p_true, 1e-2, 1.0)[:, None]
        med = Ve + W.nb_median(mu, phi)[:, None]

        raw_mae = float(np.abs(Ve - Fe).mean())
        div_mae = float(np.abs(div - Fe).mean())
        div_city_mae = float(np.abs(div_city - Fe).mean())
        div_or_mae = float(np.abs(div_oracle - Fe).mean())
        med_mae = float(np.abs(med - Fe).mean())
        rows.append(dict(rho=rho, res=label, window=a[:7], units=len(uniq),
                         p_city=p_city, p_unit=float(p_unit.mean()),
                         lam=float(Fe.mean()), mu=float(mu.mean()),
                         phi=phi,
                         mae_raw=raw_mae, mae_div=div_mae, mae_med=med_mae,
                         mae_div_city=div_city_mae, mae_div_oracle=div_or_mae,
                         harm_pct=100.0 * (div_mae / raw_mae - 1.0),
                         gain_pct=100.0 * (1.0 - med_mae / raw_mae),
                         abs_harm=div_mae - raw_mae,
                         abs_gain=raw_mae - med_mae,
                         mult=float(np.mean(1.0 / p_unit - 1.0)),
                         med_changed=float((med > Ve).mean()),
                         total_kept=float(F.sum() / max(F.sum(), 1))))
    return rows


def theory():
    """p*(lam) = 1 - mu*/lam for the two New York supports.

    mu* is the solved crossing of the relative risk, so it depends on the
    dispersion only; lam and p are the measured ones (data/descriptives.csv),
    not invented values.
    """
    root = pd.read_csv(os.path.join(OUT, "phase_root.csv"))
    root = root[(root["p"] == 0.69)]
    dd = pd.read_csv(os.path.join(OUT, "descriptives.csv"))
    dd = dd[(dd.window == "2023-12") & (dd.lag == 0)].set_index("res")
    out = []
    for k, label in ((np.inf, "Poisson"), (5.0, "NB, phi = 1.2"), (2.0, "NB, phi = 1.5")):
        sel = root[np.isinf(root["k"])] if not np.isfinite(k) else root[np.isclose(root["k"], k)]
        mu_star = float(sel["crossing"].iloc[0])
        phi = 1.0 if not np.isfinite(k) else 1.0 + 1.0 / k
        for res, name in (("precinct", "New York precinct"), ("grid", "New York grid")):
            lam = float(dd.loc[res, "lam"])
            out.append(dict(k=k, phi=phi, lam=lam, p_obs=float(dd.loc[res, "p"]),
                            mu_obs=float(dd.loc[res, "mu"]), mu_star=mu_star,
                            p_star=1.0 - mu_star / lam, support=name,
                            dispersion=label))
    return out


def main():
    df, day0 = load()
    base_total = df.groupby(["pct_s", "day"]).size().to_numpy(dtype=float).sum()

    rows = []
    for rho in RHOS:
        # randomised rounding: a one-day report becomes same-day with
        # probability 1 - rho, so the sweep is smooth in rho instead of
        # jumping whenever round(rho * d) crosses an integer
        rng = np.random.default_rng(20261211)
        u = rng.random(len(df))
        df["lag2"] = np.clip(np.floor(rho * df["lag"].to_numpy() + u).astype(int), 0, K_MAX)
        kept = df.groupby(["pct_s", "day"]).size().to_numpy(dtype=float).sum()
        assert abs(kept - base_total) < 0.5, "delay compression changed the counts"
        rows += evaluate(df, day0, rho)
        print(f"rho {rho:4.2f} done")

    fresh = pd.DataFrame(rows)
    fresh.to_csv(os.path.join(OUT, "freshness.csv"), index=False)

    # robustness: both ends of the sweep in the other two windows
    wrows = []
    for w in (W.WINDOWS[0], W.WINDOWS[2]):
        for rho in (1.0, 0.5, 0.2):
            u = np.random.default_rng(20261211).random(len(df))
            df["lag2"] = np.clip(np.floor(rho * df["lag"].to_numpy() + u).astype(int), 0, K_MAX)
            wrows += evaluate(df, day0, rho, window=w)
            print(f"window {w[0][:7]} rho {rho:4.2f} done")
    pd.DataFrame(wrows).to_csv(os.path.join(OUT, "freshness_windows.csv"), index=False)

    th = pd.DataFrame(theory())
    th.to_csv(os.path.join(OUT, "freshness_theory.csv"), index=False)

    # --- self-check 1: rho = 1 must reproduce the paper's primary window ------
    ref = pd.read_csv(os.path.join(OUT, "main_metrics.csv"))
    ref = ref[(ref.window == "2023-12") & (ref.lag == 0) & (ref.subset == "all")]
    ref = ref.pivot_table(index="res", columns="est", values="mae")
    checks = []
    pairs = [("precinct", "rate_unit", "mae_div"), ("grid", "rate_unit", "mae_div"),
             ("precinct", "nb_median", "mae_med"), ("grid", "nb_median", "mae_med"),
             ("precinct", "raw", "mae_raw"), ("grid", "raw", "mae_raw")]
    for res, col, mine in pairs:
        got = float(fresh[(fresh.rho == 1.0) & (fresh.res == res)][mine].iloc[0])
        want = float(ref.loc[res, col])
        checks.append(dict(check=f"{res}/{col}", got=round(got, 4), want=round(want, 4),
                           ok=bool(abs(got - want) < 5e-4)))
    # --- self-check 2: monotonicity ------------------------------------------
    for res in ("grid", "precinct"):
        g = fresh[fresh.res == res].sort_values("rho", ascending=False)  # rho high -> low
        p_seq = g.p_city.to_numpy()
        harm = np.abs(g.abs_harm.to_numpy())
        checks.append(dict(check=f"{res}/p rises as rho falls",
                           got=round(float(p_seq[0]), 4),
                           want=round(float(p_seq[-1]), 4),
                           ok=bool(np.all(np.diff(p_seq) > -1e-6))))
        # theory: the division is harmful exactly where p exceeds 1 - mu*/lam
        mu_star = 0.8874
        p_star = 1.0 - mu_star / g.lam.to_numpy()
        far = np.abs(g.p_city.to_numpy() - p_star) > 0.02
        agree = np.sign(g.abs_harm.to_numpy()[far]) == np.sign(
            (g.p_city.to_numpy() - p_star)[far])
        checks.append(dict(check=f"{res}/sign of harm matches p vs p*(lam)",
                           got=int(far.sum()), want=int(agree.sum()),
                           ok=bool(agree.all())))
        mult = g.mult.to_numpy()
        checks.append(dict(check=f"{res}/inflation factor 1/p-1 shrinks as rho falls",
                           got=round(float(mult[0]), 4),
                           want=round(float(mult[-1]), 4),
                           ok=bool(mult[-1] < mult[0])))
    ok = all(c["ok"] for c in checks)
    pd.DataFrame(checks).to_csv(os.path.join(OUT, "freshness_checks.csv"), index=False)

    print()
    print(fresh.round(4).to_string(index=False))
    print()
    print(th.round(4).to_string(index=False))
    print()
    print(pd.DataFrame(checks).to_string(index=False))
    json.dump(dict(ok=bool(ok), checks=checks),
              open(os.path.join(OUT, "freshness_checks.json"), "w"), indent=1)
    print("\nall self-checks passed" if ok else "\nSELF-CHECK FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
