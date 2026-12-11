"""Independent recomputation of the reversal, and of why it hides.

This script deliberately shares no code with w_all.py / w7_scale.py / w13:
its own loading, its own unit assignment, its own share shrinkage, its own
dispersion estimate. If the sign flip only appears inside one code path it is
a bug; if it appears here too it is in the data.

It also measures three reasons the flip could have gone unnoticed:

  (a) aggregate bias   - the division is unbiased in total at every support
  (b) zero cells       - most of the harm sits on cells with no incident
  (c) equal-area share - at 250 m the affected cells are a small minority

Writes data/verify_reversal.csv and prints compact tables.
"""
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "nowcast" / "data" / "nyc_complaints.parquet"
OUT = HERE / "data" / "verify_reversal.csv"

A, B = "2023-12-01", "2024-11-30"
K_MAX = 30
LAGS = (0, 1, 3, 7)
SIZES = (250, 500, 1000, 2000, 4000)


def load():
    cols = ["fr_dt", "rpt_dt", "pct", "lat", "lon"]
    df = pd.read_parquet(SRC, columns=cols)
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")]
    df = df.dropna(subset=["lat", "lon", "pct"])
    lag = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df.assign(lag=lag.to_numpy())
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)].copy()
    origin = df["fr_dt"].dt.normalize().min()
    df["day"] = (df["fr_dt"].dt.normalize() - origin).dt.days
    return df


def assign(df, kind, size=None):
    if kind == "precinct":
        return df["pct"].astype(np.int64).to_numpy()
    if kind == "grid":
        lat0 = np.floor(df["lat"].min() * 100) / 100
        lon0 = np.floor(df["lon"].min() * 100) / 100
        iy = np.floor((df["lat"].to_numpy() - lat0) / 0.01).astype(np.int64)
        ix = np.floor((df["lon"].to_numpy() - lon0) / 0.01).astype(np.int64)
        return iy * 100000 + ix
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    x, y = tr.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    iy = np.floor(y / size).astype(np.int64)
    ix = np.floor(x / size).astype(np.int64)
    return iy * 1000000 + ix


def matrices(df, code, lag):
    """(unit, day) counts with reporting lag <= `lag`, and final counts."""
    nd = int(df["day"].max()) + 1
    uniq, pos = np.unique(code, return_inverse=True)
    day = df["day"].to_numpy()
    V = np.zeros((len(uniq), nd), dtype=np.float32)
    F = np.zeros((len(uniq), nd), dtype=np.float32)
    np.add.at(F, (pos, day), 1.0)
    keep = df["lag"].to_numpy() <= lag
    np.add.at(V, (pos[keep], day[keep]), 1.0)
    return V, F


def nb_median(mu, phi):
    mu = np.maximum(mu, 0.0)
    out = stats.poisson.ppf(0.5, mu)
    if phi > 1.0 + 1e-9:
        n = np.maximum(mu / (phi - 1.0), 1e-6)
        pr = np.clip(n / (n + mu), 1e-9, 1 - 1e-9)
        out = np.where(mu > 0, stats.nbinom.ppf(0.5, n, pr), 0.0)
    return out


def run(df, kind, size=None, label=None):
    code = assign(df, kind, size)
    day = df["day"].to_numpy()
    nd = int(day.max()) + 1
    origin = df["fr_dt"].dt.normalize().min()
    d_a = int((pd.Timestamp(A) - origin).days)
    d_b = int((pd.Timestamp(B) - origin).days)
    win = np.zeros(nd, bool)
    win[d_a:d_b + 1] = True

    rows = []
    for lag in LAGS:
        V, F = matrices(df, code, lag)
        Vh, Fh = V[:, ~win].sum(1), F[:, ~win].sum(1)
        Vw, Fw = V[:, win], F[:, win]
        p_city = float(Vh.sum() / max(Fh.sum(), 1.0))
        p = (Vh + 30.0 * p_city) / (Fh + 30.0)          # own shrinkage
        lam = Fh / float((~win).sum())          # per unit-day, over history days
        mu = (1.0 - p) * lam
        # dispersion from unit-day residuals over the history window, not from
        # per-unit totals (which would fold the whole exposure into phi)
        res = F[:, ~win] - V[:, ~win] - mu[:, None]
        phi = float((res ** 2).mean() / max(mu.mean(), 1e-6))

        est = {"raw": Vw,
               "division": Vw / np.maximum(p, 1e-3)[:, None],
               "mean": Vw + mu[:, None],
               "median": Vw + nb_median(mu, phi)[:, None]}
        # where does the division's extra error live?  buckets by true count
        inc = np.abs(est["division"] - Fw) - np.abs(Vw - Fw)
        pos = np.maximum(inc, 0.0)
        tot = float(pos.sum()) or 1e-9
        buckets = {"F=0": 0.0, "F=1": 0.0, "F=2": 0.0, "F>=3": 0.0}
        for key, m in (("F=0", Fw == 0), ("F=1", Fw == 1),
                       ("F=2", Fw == 2), ("F>=3", Fw >= 3)):
            buckets[key] = float(pos[m].sum() / tot)
        rows.append(dict(support=label or str(size), lag=lag, kind="harm",
                         est="division", **{f"harm_{k}": v for k, v in buckets.items()}))

        for name, E in est.items():
            d = np.abs(E - Fw)
            rows.append(dict(
                support=label or str(size), lag=lag, est=name,
                mae=float(d.mean()),
                mae_positive=float(d[Fw > 0].mean()),
                bias_total=float((E.sum() - Fw.sum()) / max(Fw.sum(), 1)),
                zero_share=float(d[Fw == 0].sum() / max(d.sum(), 1e-9)),
                n_units=int(V.shape[0]), phi=phi,
                mu=float(mu.mean()), p=float(p.mean())))
    return rows


def main():
    df = load()
    rows = []
    for size in SIZES:
        rows += run(df, "utm", size)
    rows += run(df, "precinct", None, "precinct")
    rows += run(df, "grid", None, "grid")
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    harm = out[out.kind == "harm"].drop(columns=["kind", "mae", "mae_positive",
                                                "bias_total", "zero_share",
                                                "n_units", "phi", "mu", "p"],
                                        errors="ignore")
    harm.to_csv(HERE / "data" / "verify_harm.csv", index=False)
    out = out[out.kind != "harm"]

    piv = out.pivot_table(index=["support", "lag"], columns="est", values="mae")
    pct = (piv[["division", "median"]].div(piv["raw"], axis=0) - 1.0) * 100
    tab = pd.concat([piv.round(3), pct.round(1).add_prefix("d_")], axis=1)
    tab["mu"] = out[out.est == "raw"].set_index(["support", "lag"])["mu"].round(2)
    print(tab.to_string())

    b = out.pivot_table(index=["support", "lag"], columns="est", values="bias_total")
    print("\nrelative total bias, %:")
    print((b * 100).round(1).to_string())

    print("\nshare of the division's extra absolute error, by true count:")
    print((harm.set_index(["support", "lag"]).drop(columns=["est"], errors="ignore")
           * 100).round(0).to_string())

    z = out[out.est.isin(["division", "median"])].pivot_table(
        index=["support", "lag"], columns="est", values="zero_share")
    print("\nshare of absolute error on cells with no incident, %:")
    print((z * 100).round(0).to_string())


if __name__ == "__main__":
    main()
