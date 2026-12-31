"""One state with its two siblings, and the size of the sibling differences compared with
the Monte Carlo noise of a rerun with another random seed."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import WIDTH, load, panel, save, style

style()
E = load("example_states.npz")
meta = {m["key"]: m for m in json.loads(str(E["meta"]))}
D = load("siblings.npz")
fig = plt.figure(figsize=(WIDTH, 4.7))
xe = np.linspace(np.log10(3e-8), np.log10(1.5e-6), 45)
ye = np.linspace(-0.02, 1.0, 52)
norm = LogNorm(0.1, 1e3)
names = {"base": "Base state", "internal": "Internal-mixture sibling", "diverse": "Diverse sibling"}
for i, v in enumerate(("base", "internal", "diverse")):
    ax = fig.add_axes([0.07 + i * 0.275, 0.61, 0.255, 0.335])
    d, f, num = E[f"sib_{v}__d"], E[f"sib_{v}__f_bc"], E[f"sib_{v}__num"]
    H = np.histogram2d(np.log10(d), f, bins=[xe, ye], weights=num / 1e6)[0] / (xe[1] - xe[0])
    im = ax.pcolormesh(10 ** xe * 1e9, ye, np.where(H.T > 0, H.T, np.nan), norm=norm, cmap="viridis", rasterized=True)
    ax.set_xscale("log")
    ax.set_xlim(30, 1500)
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("Dry diameter (nm)")
    m = meta[f"sib_{v}"]
    ax.set_title(names[v], fontsize=8, pad=3)
    ax.text(0.97, 0.97, f"PM$_1$ = {m['PM1']:.1f} $\\mu$g m$^{{-3}}$\nBC = {m['M_BC'] * 1e3:.0f} ng m$^{{-3}}$\n"
            f"BC-containing: {m['frac_N_bc_gt100']:.2f}\n$\\chi$ = {m['chi_species']:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, linespacing=1.2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    if i == 0:
        ax.set_ylabel("BC mass fraction of the particle")
        panel(ax, "a", x=-0.16, y=1.02)
    else:
        ax.set_yticklabels([])
cax = fig.add_axes([0.895, 0.61, 0.013, 0.335])
fig.colorbar(im, cax=cax).set_label("Number per bin (cm$^{-3}$)", fontsize=7)

Q = [("PM1", "PM$_1$, relative"), ("frac_N_bc_gt100", "BC-containing fraction"),
     ("chi_species", "Mixing state index $\\chi$"), ("kappa_std_gt50", "Spread of $\\kappa$")]
for i, (q, lab) in enumerate(Q):
    ax = fig.add_axes([0.07 + i * 0.235, 0.135, 0.2, 0.31])
    for key, c, ls, nm in (("twin", "0.35", "-", "other random seed"), ("internal", "#1f77b4", "-", "internal-mixture sibling"),
                           ("diverse", "#d95f02", "-", "diverse sibling")):
        x = np.abs(D[f"{key}_{q}"])
        x = x[np.isfinite(x)]
        xs = np.sort(np.maximum(x, 1e-4))
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=c, ls=ls, lw=1.3, label=nm)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"|Difference| in\n{lab}", fontsize=7.5)
    if i == 0:
        ax.set_ylabel("Cumulative share of pairs")
        panel(ax, "b", x=-0.2, y=1.02)
        fig.legend(*ax.get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.48, 0.452), handlelength=1.6, columnspacing=2.0)
    else:
        ax.set_yticklabels([])
save(fig, "siblings")
