"""Figure 7: the same correction drawn on the map.

Two panels over the same 0.01 degree lattice of New York City.

A  the unreported mass that the correction assumes is there, per cell-day
B  what dividing by the completion share does to that cell's absolute error

The grey underlay is every geocoded incident in the extract, drawn as a
log-density hexbin so that the city is recognisable without a boundary file.

Per-cell errors come from `data/boot_grid.npz`, which `w_all.py` writes for the
primary window at lag 0 under DUMP=1: `raw` and `div` are (cells x days) arrays
of absolute error, so their column means are the cell's mean absolute error.
Cell order is the sorted `cell` key used by `w_all.py`, and the centroid of each
cell is the mean coordinate of the records that fall in it.
"""
import os

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, TwoSlopeNorm
from pyproj import Geod

import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "nowcast", "data", "nyc_complaints.parquet")
OUT = os.path.join(HERE, "data", "figures", "fig_map.png")
BORO = os.path.join(HERE, "data", "geo", "nybb_geoplot.geojson")
CELL = 0.01

df = pd.read_parquet(SRC, columns=["fr_dt", "rpt_dt", "delay_days", "lat", "lon"])
df = df[df["lat"].notna() & df["lon"].notna()]
df = df[(df["delay_days"] >= 0) & (df["delay_days"] <= 30)]
df = df[df["fr_dt"] >= pd.Timestamp("2019-01-01")]

key = (np.floor(df["lat"] / CELL).astype(int).astype(str) + "_" +
       np.floor(df["lon"] / CELL).astype(int).astype(str))
cent = (pd.DataFrame({"key": key, "lat": df["lat"].to_numpy(), "lon": df["lon"].to_numpy()})
        .groupby("key")[["lat", "lon"]].mean())

d = np.load(os.path.join(HERE, "data", "boot_grid.npz"))
uniq = sorted(cent.index)
cent = cent.loc[uniq]
assert len(uniq) == d["raw"].shape[0], (len(uniq), d["raw"].shape)

lon = cent["lon"].to_numpy()
lat = cent["lat"].to_numpy()
mu = d["mu"]
raw = d["raw"].mean(axis=1)
div = d["div"].mean(axis=1)
change = 100.0 * (div - raw) / np.maximum(raw, 1e-9)

hurt = float((div > raw).mean())
print("cells %d  hurt share %.3f  median change %.1f%%" % (len(uniq), hurt,
                                                          np.median(change)))

fig, ax = plt.subplots(1, 2, figsize=(fs.WIDTH, 3.45))

# city silhouette: a fixed subsample of the incidents, drawn pale
sil = df.sample(250_000, random_state=20261209)
for a in ax:
    a.scatter(sil["lon"], sil["lat"], s=0.06, c="#b9b9b9", alpha=0.55,
              linewidths=0, zorder=1)
    a.set_facecolor("white")
    a.set_aspect(1.0 / np.cos(np.deg2rad(40.7)))
    a.set_xlim(-74.27, -73.68)
    a.set_ylim(40.49, 40.92)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.set_xticks([-74.2, -74.0, -73.8])
    a.set_yticks([40.6, 40.7, 40.8, 40.9])
    a.set_xlabel("longitude", fontsize=9.0)
    a.tick_params(labelsize=9.0)

ax[0].set_ylabel("latitude", fontsize=9.0)
s1 = ax[0].scatter(lon, lat, c=mu, s=9, marker="s", cmap="YlGnBu",
                   norm=LogNorm(vmin=0.02, vmax=8.0), edgecolors="none", zorder=3)
cb1 = fig.colorbar(s1, ax=ax[0], orientation="horizontal", fraction=0.045,
                   pad=0.16, aspect=28)
cb1.set_label(r"$\mu$, unreported incidents per cell-day", fontsize=9.4)
cb1.ax.tick_params(labelsize=8.6)

x0, y0 = -74.255, 40.515


def lon_span_for_km(km, lat):
    """Longitude span, in degrees, of a horizontal geodesic of `km` at `lat`.

    The naive 5/111.32 constant is the equatorial value; at 40.7 N a degree of
    longitude is only 84.4 km, so that constant would draw a bar 24% short.
    """
    g = Geod(ellps="WGS84")
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, _, dist = g.inv(-74.0, lat, -74.0 + mid, lat)
        if dist < km * 1000.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


km5 = lon_span_for_km(5.0, y0)

ax[0].plot([x0, x0 + km5], [y0, y0], color="black", lw=1.4, solid_capstyle="butt", zorder=5)
ax[0].text(x0 + km5 / 2, y0 + 0.008, "5 km", ha="center", fontsize=8.4, zorder=5)

# borough outlines: Census TIGER/Line 2020 block groups of the five NYC
# counties, dissolved to county (= borough) polygons
boro = json.load(io.open(BORO, encoding="utf-8")) if False else json.load(
    open(BORO, encoding="utf-8"))
# (x, y, rotation) - Manhattan is a thin strip, so its label is turned
LABEL = {"Manhattan": (-73.982, 40.755, 74), "Bronx": (-73.872, 40.868, 0),
         "Queens": (-73.760, 40.735, 0), "Brooklyn": (-73.955, 40.612, 0),
         "Staten\nIsland": (-74.183, 40.585, 0)}
MIN_AREA = 6e-4  # deg^2: drops marsh specks that would clutter the outline
import matplotlib.patheffects as pe
for f in boro["features"]:
    name = f["properties"]["BoroName"]
    geom = f["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        ring = poly[0]
        xs = [pt[0] for pt in ring]
        ys = [pt[1] for pt in ring]
        area = abs(sum(xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
                       for i in range(len(xs) - 1))) / 2.0
        if area < MIN_AREA:
            continue
        for a in ax:
            a.plot(xs, ys, color="#4d4d4d", lw=0.40, alpha=0.60, zorder=4,
                   solid_joinstyle="round")
    key = "Staten\nIsland" if name == "Staten Island" else name
    x, y, rot = LABEL[key]
    for a in ax:
        a.text(x, y, name, fontsize=8.6, color="#2b2b2b", ha="center", va="center",
               rotation=rot, zorder=6,
               path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

ax[0].set_title("A. Expected unreported mass", fontsize=9.6)

norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=120)
fin = np.isfinite(change)
ax[1].scatter(lon[~fin], lat[~fin], s=9, marker="s", c="#e3e3e3",
              edgecolors="none", zorder=2)
s2 = ax[1].scatter(lon[fin], lat[fin], c=change[fin], s=9, marker="s",
                   cmap="RdBu_r", norm=norm, edgecolors="none", zorder=3)
cb2 = fig.colorbar(s2, ax=ax[1], orientation="horizontal", fraction=0.045,
                   pad=0.16, aspect=28)
cb2.set_label("change in absolute error (%)",
              fontsize=9.4)
cb2.ax.tick_params(labelsize=8.6)
ax[1].set_title("B. Relative change in absolute error", fontsize=9.6)

fig.tight_layout(pad=0.3, w_pad=2.2)
fig.savefig(OUT, bbox_inches="tight", dpi=300)
print("saved", OUT)
