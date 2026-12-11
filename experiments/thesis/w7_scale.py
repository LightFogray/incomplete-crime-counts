"""E2/E5: does the sign of the division really depend on spatial support?

Nested supports on one record set: square cells of 250, 500, 1000, 2000 and
4000 m in UTM 18N, each built twice (two grid origins, one shifted by half a
cell). For every support the same three predictors are scored on the same
absolute loss at lag 0:

    raw      the visible count
    division the visible count divided by the unit's completion share
    median   the visible count plus the median of the unreported mass

E5 asks whether aggregating the fine-scale medians reproduces the median at the
coarse scale. It does not, and the size of the gap is reported.

Outputs
    data/scale_curve.csv   one row per support x origin x window x estimator
    data/scale_units.csv   the unit table (mu, share, count) per support
    data/scale_agg.csv     E5 aggregation check
"""
import os

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import poisson, nbinom

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data")

SIZES = (250, 500, 1000, 2000, 4000)
WINDOWS = [("2022-12-01", "2023-11-30"),
           ("2023-12-01", "2024-11-30"),
           ("2024-12-01", "2025-11-30")]
K_MAX = 30
LAG = 0


def mom_kappa(p, n):
    ok = np.isfinite(p) & (n > 0)
    if ok.sum() < 10:
        return float("inf")
    pbar = float(np.average(p[ok], weights=n[ok]))
    tau2 = float(np.average((p[ok] - pbar) ** 2, weights=n[ok]) - pbar * (1 - pbar) / n[ok].mean())
    if tau2 <= 1e-12:
        return float("inf")
    return float(max(pbar * (1 - pbar) / tau2 - 1.0, 0.0))


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, nbinom.ppf(0.5, n, pr), 0.0)
    return out


def load():
    df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "lat", "lon"])
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"])
    day0 = df["fr_dt"].min().normalize()
    df["day"] = (df["fr_dt"].dt.normalize() - day0).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    x, y = tr.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    df["x"], df["y"] = x, y
    return df, day0, int(df["day"].max()) + 1


def build(df, size, shift):
    """Dense (unit, day) final counts and lag-0 visible counts."""
    ix = np.floor((df["x"].to_numpy() - shift) / size).astype(np.int64)
    iy = np.floor((df["y"].to_numpy() - shift) / size).astype(np.int64)
    key = pd.Series(ix * 100000 + iy)
    uniq, uc = np.unique(key.to_numpy(), return_inverse=True)
    ndays = int(df["day"].max()) + 1
    F = np.zeros((len(uniq), ndays), dtype=np.int16)
    V = np.zeros((len(uniq), ndays), dtype=np.int16)
    np.add.at(F, (uc, df["day"].to_numpy()), 1)
    m0 = df["lag"].to_numpy() == 0
    np.add.at(V, (uc[m0], df["day"].to_numpy()[m0]), 1)
    return F, V


def score(F, V, ed, hd, rows, size, shift, tag):
    lam = F[:, hd].mean(axis=1).astype(float)
    Nh = F[:, hd].sum(axis=1).astype(float)
    Vh = V[:, hd].sum(axis=1).astype(float)
    p_raw = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
    p_city = float(Vh.sum() / max(Nh.sum(), 1.0))
    kap = mom_kappa(p_raw, Nh)
    p_raw = np.where(np.isfinite(p_raw), p_raw, p_city)
    p = (Nh * p_raw + kap * p_city + p_city) / (Nh + kap + 1.0) if np.isfinite(kap) else np.full_like(p_raw, p_city)
    mu = np.minimum((1.0 - np.clip(p, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)

    # dispersion from mature residuals, in chunks to keep memory flat
    acc, den = 0.0, 0.0
    step = max(1, 4_000_000 // max(len(hd), 1))
    for s in range(0, F.shape[0], step):
        e = min(s + step, F.shape[0])
        r = (F[s:e][:, hd] - V[s:e][:, hd]).astype(np.float32) - mu[s:e, None].astype(np.float32)
        acc += float((r ** 2).sum())
        den += float(mu[s:e].sum()) * len(hd)
    phi = acc / max(den, 1e-6)

    Ve = V[:, ed].astype(float)
    Fe = F[:, ed].astype(float)
    med = nb_median(mu, phi)
    preds = {"raw": Ve,
             "division": Ve / np.maximum(p, 1e-3)[:, None],
             "median": Ve + med[:, None],
             "mean": Ve + mu[:, None]}
    for name, P in preds.items():
        rows.append(dict(size_m=size, shift_m=int(shift), window=tag, lag=LAG, est=name,
                         mae=float(np.abs(P - Fe).mean()), mu=float(mu.mean()),
                         p=float(p_city), phi=float(phi), units=int(F.shape[0]),
                         n=int(F.shape[0] * len(ed)),
                         changed=float((med > 0).mean())))
    return dict(size_m=size, shift_m=int(shift), window=tag, mu=float(mu.mean()),
                p=float(p_city), phi=float(phi), units=int(F.shape[0]),
                lam=float(lam.mean()), changed=float((med > 0).mean()))


def main():
    df, day0, ndays = load()
    rows, units, agg = [], [], []
    for size in SIZES:
        for shift in (0, size // 2):
            F, V = build(df, size, shift)
            print(f"size={size} shift={shift} units={F.shape[0]} days={F.shape[1]}", flush=True)
            # E5 needs the fine-scale medians, so keep the last 250 m fit
            for a, b in WINDOWS:
                ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
                ed = ed[(ed >= 0) & (ed < ndays)]
                hd = np.setdiff1d(np.arange(ndays), ed)
                units.append(score(F, V, ed, hd, rows, size, shift, a[:7]))
            if size == 250 and shift == 0:
                fine = (F, V)
            if size == 1000 and shift == 0:
                coarse = (F, V)
            del F, V

    # E5: sum of fine medians versus coarse median, same window, same origin
    Ff, Vf = fine
    Fc, Vc = coarse
    df2 = df[df["lag"] == 0]
    # map each event to both supports to build a transition table
    for a, b in WINDOWS:
        ed = np.array([(d - day0).days for d in pd.date_range(a, b, freq="D")])
        ed = ed[(ed >= 0) & (ed < ndays)]
        hd = np.setdiff1d(np.arange(ndays), ed)
        def fit(F, V):
            lam = F[:, hd].mean(axis=1).astype(float)
            Nh = F[:, hd].sum(axis=1).astype(float)
            Vh = V[:, hd].sum(axis=1).astype(float)
            pr = np.divide(Vh, Nh, out=np.full_like(Vh, np.nan), where=Nh > 0)
            pc = float(Vh.sum() / max(Nh.sum(), 1.0))
            k = mom_kappa(pr, Nh)
            pr = np.where(np.isfinite(pr), pr, pc)
            p = (Nh * pr + k * pc + pc) / (Nh + k + 1.0) if np.isfinite(k) else np.full_like(pr, pc)
            mu = np.minimum((1.0 - np.clip(p, 1e-2, 1.0)) * lam, 3.0 * lam + 3.0)
            acc, den = 0.0, 0.0
            for s in range(0, F.shape[0], max(1, 4_000_000 // len(hd))):
                e = min(s + 4000, F.shape[0])
                r = (F[s:e][:, hd] - V[s:e][:, hd]).astype(np.float32) - mu[s:e, None].astype(np.float32)
                acc += float((r ** 2).sum()); den += float(mu[s:e].sum()) * len(hd)
            return mu, nb_median(mu, acc / max(den, 1e-6))
        muf, medf = fit(Ff, Vf)
        muc, medc = fit(Fc, Vc)
        # assign fine cells to coarse cells by geometry
        ix = np.floor((df["x"].to_numpy()) / 250).astype(np.int64)
        iy = np.floor((df["y"].to_numpy()) / 250).astype(np.int64)
        kf = pd.Series(ix * 100000 + iy)
        uf, ucf = np.unique(kf.to_numpy(), return_inverse=True)
        cx = np.floor((df["x"].to_numpy()) / 1000).astype(np.int64)
        cy = np.floor((df["y"].to_numpy()) / 1000).astype(np.int64)
        kc = pd.Series(cx * 100000 + cy)
        uc, ucc = np.unique(kc.to_numpy(), return_inverse=True)
        # fine unit -> coarse unit (every fine unit contains events, so the map is total)
        f2c = np.zeros(len(uf), dtype=np.int64)
        f2c[ucf] = ucc
        sumf = np.bincount(f2c, weights=medf, minlength=len(uc))
        cm = medc
        diff = np.abs(sumf - cm)
        agg.append(dict(window=a[:7], coarse_units=int(len(uc)), linked=int(len(uf)),
                        mean_abs_gap=float(diff.mean()),
                        share_gap_over_1=float((diff > 1).mean()),
                        corr=float(np.corrcoef(sumf, cm)[0, 1])))
        del muf, medf, muc, medc

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "scale_curve.csv"), index=False)
    pd.DataFrame(units).to_csv(os.path.join(OUT, "scale_units.csv"), index=False)
    pd.DataFrame(agg).to_csv(os.path.join(OUT, "scale_agg.csv"), index=False)

    d = pd.DataFrame(rows)
    for (size, shift), g in d.groupby(["size_m", "shift_m"]):
        t = g.pivot_table(index="window", columns="est", values="mae")
        print(f"\n== {size} m shift {shift}\n{t.round(4).to_string()}")
    print("\n== E5 aggregation\n" + pd.DataFrame(agg).round(3).to_string())


if __name__ == "__main__":
    main()
