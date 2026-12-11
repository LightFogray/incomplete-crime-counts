"""S6-Zero: can neighbourhood activity identify cells that look empty today but
will end up with a recorded crime?

Question (frozen by the user):
    For cells with zero records visible at lag 0, do the *current* records of
    neighbouring cells help predict  P(final count > 0)  and  E[count | > 0]?

Models (only three, as approved):
    B0  cell's own mature history + calendar
    B1  B0 + neighbours' current (lag-0) activity
    B2  B1 + neighbours' mature historical intensity

Controls:
    * random-neighbour permutation with the same degree distribution
    * strict temporal hold-out: train 2022-01-01..2023-12-31, test 2024-12-01..2025-09-30
    * features never use records newer than the simulated snapshot day

Outputs: s7_zero_metrics.csv / .json, s7_zero_predictions.parquet
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CELL = 0.01
K_MAX = 30
HIST_LO, HIST_HI = 395, 31          # mature history window (days before d)
TRAIN = ("2022-01-01", "2023-12-31")
TEST = ("2024-12-01", "2025-09-30")
SEED = 20261205


def build_grid():
    df = pd.read_parquet(os.path.join(DATA, "nyc_complaints.parquet"))
    df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")].dropna(subset=["lat", "lon"]).copy()
    df["day"] = (df["fr_dt"].dt.normalize() - df["fr_dt"].dt.normalize().min()).dt.days
    df["lag"] = (df["rpt_dt"].dt.normalize() - df["fr_dt"].dt.normalize()).dt.days
    df = df[(df["lag"] >= 0) & (df["lag"] <= K_MAX)]
    df["gx"] = np.floor(df["lon"] / CELL).astype(int)
    df["gy"] = np.floor(df["lat"] / CELL).astype(int)
    cells = df[["gy", "gx"]].drop_duplicates().sort_values(["gy", "gx"]).reset_index(drop=True)
    key = {(int(r.gy), int(r.gx)): i for i, r in cells.iterrows()}
    df["cell"] = [key[(a, b)] for a, b in zip(df["gy"], df["gx"])]
    day0 = df["fr_dt"].dt.normalize().min()
    C = len(cells)
    D = int(df["day"].max()) + 1
    Y = np.zeros((C, D, K_MAX + 1), dtype=np.int16)
    np.add.at(Y, (df["cell"].to_numpy(), df["day"].to_numpy(), df["lag"].to_numpy()), 1)
    return Y, cells, key, day0


def neighbours(cells, key, rng=None, n_random=None):
    """8-connectivity; if rng is given, return a permuted control instead."""
    C = len(cells)
    gys = cells["gy"].to_numpy()
    gxs = cells["gx"].to_numpy()
    if rng is None:
        out = []
        for i in range(C):
            nb = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    j = key.get((gys[i] + dy, gxs[i] + dx))
                    if j is not None:
                        nb.append(j)
            out.append(np.array(nb, dtype=np.int32))
        return out
    deg = np.array([len(neighbours(cells, key)[i]) for i in range(C)]) if n_random is None else n_random
    out = []
    for i in range(C):
        k = int(deg[i]) if np.ndim(deg) else int(deg)
        cand = rng.choice(C, size=min(k, C - 1), replace=False)
        out.append(cand.astype(np.int32))
    return out


def gather(Y, nb, days, lag):
    """(C, T) arrays: own visible, neighbour sum / max / nonzero count."""
    vis = Y[:, days, : lag + 1].sum(axis=2).astype(np.float32)
    C = vis.shape[0]
    nb_sum = np.zeros_like(vis)
    nb_max = np.zeros_like(vis)
    nb_nz = np.zeros_like(vis)
    for i in range(C):
        j = nb[i]
        if len(j) == 0:
            continue
        v = vis[j, :]
        nb_sum[i] = v.sum(axis=0)
        nb_max[i] = v.max(axis=0)
        nb_nz[i] = (v > 0).sum(axis=0)
    return vis, nb_sum, nb_max, nb_nz


def hist_mean(F, days):
    """Mean final daily count over [d-395, d-31] for each cell and day."""
    cum = np.cumsum(F, axis=1)
    lo = np.clip(days - HIST_LO, 0, None)
    hi = np.clip(days - HIST_HI, 0, None)
    num = cum[:, hi] - cum[:, lo]
    den = np.maximum(hi - lo, 1)
    return (num / den).astype(np.float32)


def make_xy(Y, F, nb, days, day0, use_nb=True, use_nb_hist=False):
    vis, nb_sum, nb_max, nb_nz = gather(Y, nb, days, 0)
    hm = hist_mean(F, days)
    T = len(days)
    dow = np.array([(day0 + pd.Timedelta(days=int(d))).dayofweek for d in days])
    month = np.array([(day0 + pd.Timedelta(days=int(d))).month for d in days])
    cols = {
        "hist_mean": hm,
        "city_hist": np.tile(hm.mean(axis=0), (hm.shape[0], 1)),
        "dow": np.tile(dow.astype(np.float32), (hm.shape[0], 1)),
        "month": np.tile(month.astype(np.float32), (hm.shape[0], 1)),
        "is_weekend": np.tile((dow >= 5).astype(np.float32), (hm.shape[0], 1)),
    }
    if use_nb:
        cols.update({"nb_sum": nb_sum, "nb_max": nb_max, "nb_nz": nb_nz})
    if use_nb_hist:
        nb_hist = np.zeros_like(hm)
        for i in range(hm.shape[0]):
            j = nb[i]
            if len(j):
                nb_hist[i] = hm[j].mean(axis=0)
        cols["nb_hist"] = nb_hist
    X = np.column_stack([v.reshape(-1) for v in cols.values()])
    y = F[:, days].reshape(-1).astype(np.float32)
    vis_flat = vis.reshape(-1)
    return X, y, vis_flat, vis, list(cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA)
    args = ap.parse_args()

    Y, cells, key, day0 = build_grid()
    F = Y.sum(axis=2).astype(np.float32)
    nb = neighbours(cells, key)
    deg = np.array([len(n) for n in nb])
    print(f"cells={len(cells)} days={Y.shape[1]} mean degree={deg.mean():.2f} "
          f"isolated={int((deg == 0).sum())}")

    tr_days = np.array([(d - day0).days for d in pd.date_range(*TRAIN, freq="D")])
    te_days = np.array([(d - day0).days for d in pd.date_range(*TEST, freq="D")])
    te_days = te_days[te_days < Y.shape[1] - K_MAX]   # labels must be mature
    print(f"train {len(tr_days)}d, test {len(te_days)}d "
          f"({pd.Timestamp(TEST[0]).date()}..{pd.Timestamp(TEST[1]).date()})")

    rng = np.random.default_rng(SEED)
    nb_rand = neighbours(cells, key, rng=rng, n_random=deg)

    results = {}
    preds_store = {}
    for name, use_nb, use_nbh, nbset in [
        ("B0", False, False, nb),
        ("B1", True, False, nb),
        ("B2", True, True, nb),
        ("B1_random", True, False, nb_rand),
    ]:
        Xtr, ytr, vtr, _, _ = make_xy(Y, F, nbset, tr_days, day0, use_nb, use_nbh)
        Xte, yte, vte, _, feats = make_xy(Y, F, nbset, te_days, day0, use_nb, use_nbh)
        # the question is about cells that look EMPTY at lag 0
        mtr = vtr == 0
        mte = vte == 0
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                             max_leaf_nodes=31, min_samples_leaf=40,
                                             random_state=SEED, early_stopping=True)
        clf.fit(Xtr[mtr], (ytr[mtr] > 0).astype(int))
        p = clf.predict_proba(Xte[mte])[:, 1]
        yb = (yte[mte] > 0).astype(int)
        # stage 2: count given positive
        reg = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.06,
                                            max_leaf_nodes=31, min_samples_leaf=40,
                                            random_state=SEED, early_stopping=True)
        pos = mtr & (ytr > 0)
        reg.fit(Xtr[pos], ytr[pos])
        mu = reg.predict(Xte[mte])
        est = p * mu
        res = dict(
            n_zero=int(mte.sum()),
            prevalence=float(yb.mean()),
            pr_auc=float(average_precision_score(yb, p)),
            roc_auc=float(roc_auc_score(yb, p)),
            brier=float(brier_score_loss(yb, p)),
            mae_zero=float(np.abs(est - yte[mte]).mean()),
            mae_zero_constant=float(np.abs(yte[mte]).mean()),
            recall_at_50=float(((p >= 0.5) & (yb == 1)).sum() / max(yb.sum(), 1)),
            precision_at_50=float((yb[p >= 0.5]).mean()) if (p >= 0.5).any() else float("nan"),
            n_features=len(feats),
        )
        results[name] = res
        preds_store[name] = (p, mu, est, yte[mte], mte)
        print(f"{name:10s} PR-AUC {res['pr_auc']:.4f}  ROC {res['roc_auc']:.4f}  "
              f"Brier {res['brier']:.5f}  MAE(zero) {res['mae_zero']:.4f} "
              f"(const {res['mae_zero_constant']:.4f})")

    # ---- full-grid effect -------------------------------------------------
    # baseline map: global rate division; new map: same, plus model mass in zero cells
    vis_all, _, _, _ = gather(Y, nb, te_days, 0)
    rate = vis_all.sum() / max(F[:, te_days].sum(), 1)
    base_map = vis_all / rate
    p, mu, est, yte, mte = preds_store["B2"]
    new_flat = base_map.reshape(-1).copy()
    new_flat[mte] = est
    truth_flat = F[:, te_days].reshape(-1)
    results["full_grid"] = dict(
        rate=float(rate),
        mae_rate=float(np.abs(base_map.reshape(-1) - truth_flat).mean()),
        mae_rate_plus_zero=float(np.abs(new_flat - truth_flat).mean()),
    )
    print("full grid MAE: rate division %.4f -> +zero model %.4f"
          % (results["full_grid"]["mae_rate"], results["full_grid"]["mae_rate_plus_zero"]))

    with open(os.path.join(args.out, "s7_zero_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    pd.DataFrame(results).T.to_csv(os.path.join(args.out, "s7_zero_metrics.csv"))
    np.savez_compressed(os.path.join(args.out, "s7_zero_preds.npz"),
                        p=p, mu=mu, est=est, truth=yte, mask=mte)
    print("wrote s7_zero_metrics.json / .csv / s7_zero_preds.npz")


if __name__ == "__main__":
    main()
