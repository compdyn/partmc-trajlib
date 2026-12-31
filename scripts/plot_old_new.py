"""An urban-plume library (Gasparik et al., 2020) and PartMC-TrajLib against the same observations."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import C_OLD, DATA, WIDTH, load, panel, save, style

style()
c = pd.read_csv(os.path.join(DATA, "coverage_obs.csv")).set_index("set")
sets = ["ATom, > 900 hPa", "SGP", "ENA", "ASI", "MAO", "MOS", "ANX"]
labs = ["ATom\n> 900 hPa", "SGP", "ENA", "ASI", "MAO", "MOS", "ANX"]
fig = plt.figure(figsize=(WIDTH, 5.0))
ax = fig.add_axes([0.09, 0.60, 0.89, 0.33])
x = np.arange(len(sets))
w = 0.26
for j, (col, colr, light, lab) in enumerate((("old", C_OLD, "#f6c9a0", "Gasparik et al. (2020), 500 states"),
                                             ("rel500_", "#5b8fc9", "#c9dcf0", "PartMC-TrajLib, 500 states drawn at random"),
                                             ("rel", "#1f5fa8", "#a6c8e6", "PartMC-TrajLib, all states"))):
    v2 = c.loc[sets, col + "2"].values
    v1 = c.loc[sets, col + "1"].values
    ax.bar(x + (j - 1) * w, v2, w * 0.92, color=light, ec="0.2", lw=0.5)
    ax.bar(x + (j - 1) * w, v1, w * 0.92, color=colr, ec="0.2", lw=0.5, label=lab)
ax.set_xticks(x)
ax.set_xticklabels(labs)
ax.set_ylim(0, 1)
ax.set_ylabel("Share of observed samples\nwith a library state nearby")
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=7, handlelength=1.3, columnspacing=1.2)
panel(ax, "a", x=-0.07, y=1.02)

D = load("old_new.npz")
keys = [str(k) for k in D["keys"]]
ix = {k: i for i, k in enumerate(keys)}
P = [("N_ait", "N_acc", "Aitken-mode number, 12–80 nm (cm$^{-3}$)", "Accumulation-mode number,\n80–1000 nm (cm$^{-3}$)", True, True),
     ("kappa_nr_ams", "ccn01_acc", "$\\kappa$ of the non-refractory submicron material", "CCN(0.1 %) / accumulation-mode\nnumber", False, False),
     ("dip", "f_salt", "Depth of the minimum between the modes", "Sea-salt share of 200–1000 nm\nparticles", False, False)]
for i, (kx, ky, lx, ly, logx, logy) in enumerate(P):
    a = fig.add_axes([0.09 + i * 0.325, 0.09, 0.235, 0.36])
    for arr, col, ms, al, lab, z in ((D["new"], "#7fa6d6", 1.6, 0.35, "PartMC-TrajLib", 1), (D["atom"], "0.1", 1.8, 0.45, "ATom, > 900 hPa", 2),
                                     (D["old"], C_OLD, 3.0, 0.9, "Gasparik et al. (2020)", 3)):
        a.plot(arr[:, ix[kx]], arr[:, ix[ky]], "o", ms=ms, mfc=col, mec="none", alpha=al, label=lab, zorder=z,
               rasterized=True)
    if logx:
        a.set_xscale("log")
        a.set_xlim(1, 3e4)
    if logy:
        a.set_yscale("log")
        a.set_ylim(1, 3e4)
    if kx == "kappa_nr_ams":
        a.set_xlim(0, 0.9)
        a.set_ylim(0, 1.5)
    if kx == "dip":
        a.set_xlim(0, 1.02)
        a.set_ylim(-0.02, 1.02)
    a.set_xlabel(lx, fontsize=7)
    a.set_ylabel(ly, fontsize=7)
    panel(a, "bcd"[i], x=-0.2, y=1.02)
    if i == 0:
        lg = a.legend(loc="upper left", fontsize=6.3, markerscale=2.5, handletextpad=0.1, borderaxespad=0.1)
        for h in lg.legend_handles:
            h.set_alpha(1)
save(fig, "old_new")
