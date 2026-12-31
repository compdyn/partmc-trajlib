"""Coverage of the pooled populations of a global particle-resolved model run by the
library: saturation with the number of ensembles, and the populations that stay uncovered."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import C_MODEL, DATA, WIDTH, load, panel, save, style

style()
s = pd.read_csv(os.path.join(DATA, "saturation.csv"))
G = load("global_model.npz")
L = load("global_model_lib.npz")
fig = plt.figure(figsize=(WIDTH, 5.1))
ax = fig.add_axes([0.085, 0.585, 0.37, 0.36])
g = s.groupby("n_ens")
for col, c, lab in (("uncovered1", C_MODEL, "model air mass not covered, tolerance"),
                    ("uncovered2", "#c2a5cf", "model air mass not covered, twice the tolerance"),
                    ("novel1", "#1f5fa8", "new states of one more ensemble, tolerance"),
                    ("novel2", "#a6c8e6", "new states of one more ensemble, twice the tolerance")):
    m = g[col].mean().dropna()
    ax.plot(m.index, m.values, "-o", ms=3, color=c, label=lab)
    ax.fill_between(m.index, g[col].min().dropna().values, g[col].max().dropna().values, color=c, alpha=0.2, lw=0)
ax.set_yscale("log")
ax.set_xlim(0.5, 16.5)
ax.set_ylim(3e-3, 1)
ax.set_xticks([1, 2, 4, 8, 12, 16])
ax.set_xlabel("Number of ensembles")
ax.set_ylabel("Share")
ax.legend(loc="lower left", bbox_to_anchor=(1.04, 0.3), fontsize=7, handlelength=1.6)
panel(ax, "a", x=-0.15, y=1.02)

unc = G["dist_release"] > 2
low = np.ones(len(unc), bool)
ax2 = fig.add_axes([0.085, 0.08, 0.50, 0.40])
lon = np.where(G["lon"] > 180, G["lon"] - 360, G["lon"])
ax2.plot(lon[~unc], G["lat"][~unc], ".", ms=1.2, color="0.75", rasterized=True)
hi = G["inorg_frac"] > 0.97
ax2.plot(lon[unc & hi], G["lat"][unc & hi], ".", ms=2.4, color="#c1272d", rasterized=True)
ax2.plot(lon[unc & ~hi], G["lat"][unc & ~hi], ".", ms=2.4, color="#e08a1e", rasterized=True)
ax2.set_xlim(-180, 180)
ax2.set_ylim(-90, 90)
ax2.set_xticks(range(-180, 181, 60))
ax2.set_yticks(range(-90, 91, 30))
ax2.set_xlabel("Longitude (°)")
ax2.set_ylabel("Latitude (°)")
panel(ax2, "b", x=-0.11, y=1.02)

# (c) the two kinds of uncovered air: hygroscopicity against the BC cores
ax3 = fig.add_axes([0.69, 0.08, 0.29, 0.40])
n = lambda D: D["kappa_mean_gt50"]
f = lambda D: D["frac_N_rbc_gt100"]
ax3.plot(f(L), n(L), ".", ms=1.0, color="#7fa6d6", alpha=0.35, rasterized=True)
for m, c, ms, al in ((~unc, "0.45", 1.2, 0.4), (unc & hi, "#c1272d", 2.0, 0.7), (unc & ~hi, "#e08a1e", 2.0, 0.7)):
    ax3.plot(f(G)[m], n(G)[m], ".", ms=ms, color=c, alpha=al, rasterized=True)
for c, lab in (("#7fa6d6", "library"), ("0.45", "model, covered"), ("#c1272d", "model, not covered,\ninorganic share > 0.97"),
               ("#e08a1e", "model, not covered,\nother")):
    ax3.plot([], [], "o", ms=3.5, color=c, label=lab)
ax3.legend(loc="upper right", fontsize=6.3, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.35)
ax3.set_xlim(-0.02, 1)
ax3.set_ylim(0, 1.25)
ax3.set_xlabel("Fraction of particles > 100 nm with a BC core")
ax3.set_ylabel("Mean $\\kappa$ of particles > 50 nm")
panel(ax3, "c", x=-0.17, y=1.02)
save(fig, "global_model")
