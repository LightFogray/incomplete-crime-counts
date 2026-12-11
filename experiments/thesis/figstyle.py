"""Shared plotting style for the manuscript figures.

Figures are drawn at their printed width (6.5 in, one text column of the
journal) so that a point in the source file is a point on the page: nothing is
down-scaled afterwards, and the smallest label stays at 7 pt or above.

Colours follow the Okabe-Ito colour-blind-safe palette, and every series also
carries its own marker and line style so that the figures survive greyscale
printing.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH = 6.5  # inches, printed width

C = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "orange": "#E69F00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#8C8C8C",
    "lightgrey": "#D0D0D0",
    "black": "#111111",
}

plt.rcParams.update({
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "lines.linewidth": 1.15,
    "lines.markersize": 3.6,
    "patch.linewidth": 0.5,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
