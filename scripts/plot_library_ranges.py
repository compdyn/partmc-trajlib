"""Ranges of the main properties of the states by air-mass class, the median size
distributions by class, and the generation depth."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSES, COLOR, DATA, LABEL, WIDTH, load, panel, save, style, summary

style()
r = pd.read_csv(os.path.join(DATA, "library_ranges.csv"))
S = summary()
rows = CLASSES + ["fresh_plume", "all_airmass"]
lab = dict(LABEL, all_airmass="All (air-mass weighted)")
col = dict(COLOR, all_airmass="white")
Q = [("N_gt10", "Number > 10 nm (cm$^{-3}$)", True, 1), ("PM1", "PM$_1$ ($\\mu$g m$^{-3}$)", True, 1),
     ("ccn03_frac", "CCN(0.3 %) / number", False, 1), ("kappa_mean_gt50", "Mean $\\kappa$ (> 50 nm)", False, 1),
     ("chi_species", "Mixing state index $\\chi$", False, 1),
     ("frac_N_bc_gt100", "BC-containing fraction (> 100 nm)", False, 1)]
fig, axs = plt.subplots(3, 3, figsize=(WIDTH, 6.9), gridspec_kw=dict(left=0.19, right=0.985, top=0.975, bottom=0.065,
                                                                   wspace=0.12, hspace=0.42,
                                                                   height_ratios=[1, 1, 0.9]))
y = np.arange(len(rows))[::-1]
for ax, (q, xl, logx, _), letter in zip(axs[:2].ravel(), Q, "abcdef"):
    g = r[r.quantity == q].set_index("class")
    for i, c in enumerate(rows):
        p = g.loc[c]
        ax.plot([p.p1, p.p99], [y[i], y[i]], color="0.55", lw=0.5, zorder=1)
        ax.plot([p.p5, p.p95], [y[i], y[i]], color="0.15", lw=0.9, zorder=2)
        ax.barh(y[i], p.p75 - p.p25, 0.62, left=p.p25, color=col[c], ec="0.15", lw=0.6, zorder=3)
        ax.plot([p.p50, p.p50], [y[i] - 0.31, y[i] + 0.31], color="white" if c in ("urban", "marine") else "black",
                lw=1.1, zorder=4)
    if logx:
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, 1.0 if q != "kappa_mean_gt50" else 1.0)
    ax.set_xlabel(xl)
    ax.set_yticks(y)
    ax.set_yticklabels([lab[c] for c in rows] if ax in axs[:, 0] else [])
    ax.axhline(0.5, color="0.6", lw=0.5, ls=":")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    panel(ax, letter, x=0.0 if ax not in axs[:, 0] else -0.02, y=1.0)

# size distributions by class and depth
for a in axs[2]:
    a.remove()
gs = axs[2, 0].get_gridspec()
axg = fig.add_axes([0.085, 0.065, 0.50, 0.235])
B = load("biases.npz")
dm = B["dmid"] * 1e9
for c in CLASSES + ["fresh_plume"]:
    axg.plot(dm, np.maximum(B[f"spec_class_{c}"][1], 1e-3), color=COLOR[c], lw=1.3, label=LABEL[c])
axg.set_xscale("log")
axg.set_yscale("log")
axg.set_xlim(8, 2000)
axg.set_ylim(1, 5e4)
axg.set_xlabel("Dry diameter (nm)")
axg.set_ylabel("Median d$N$/dlog$_{10}D$ (cm$^{-3}$, STP)")
panel(axg, "g", x=-0.1, y=1.0)
axh = fig.add_axes([0.685, 0.065, 0.30, 0.235])
h = np.array(S["depth_hist"], float)
axh.bar(np.arange(len(h)), h / 1e3, width=1.0, color="0.45")
axh.set_xlim(0, 95)
axh.set_xlabel("Generation depth")
axh.set_ylabel("Base states (thousands)")
panel(axh, "h", x=-0.14, y=1.0)
save(fig, "library_ranges")
