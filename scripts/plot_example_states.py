"""Eight states of the library, one per class, as particle-resolved maps of dry diameter and
hygroscopicity."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import LABEL, WIDTH, load, save, style

style()
E = load("example_states.npz")
meta = {m["key"]: m for m in json.loads(str(E["meta"]))}
keys = ["urban", "polluted_continental", "forest", "biomass_burning", "dust", "marine", "polar", "free_troposphere"]
fig, axs = plt.subplots(2, 4, figsize=(WIDTH, 3.75), sharex=True, sharey=True,
                        gridspec_kw=dict(left=0.065, right=0.905, top=0.93, bottom=0.115, wspace=0.07, hspace=0.24))
xe = np.linspace(np.log10(8e-9), np.log10(5e-6), 57)
ye = np.linspace(0, 1.3, 53)
YMAX = 1.62
norm = LogNorm(0.3, 3e3)
for ax, k in zip(axs.ravel(), keys):
    d, kap, num = E[f"{k}__d"], E[f"{k}__kappa"], E[f"{k}__num"]
    H = np.histogram2d(np.log10(d), kap, bins=[xe, ye], weights=num / 1e6)[0] / (xe[1] - xe[0])
    im = ax.pcolormesh(10 ** xe * 1e9, ye, np.where(H.T > 0, H.T, np.nan), norm=norm, cmap="viridis",
                       rasterized=True)
    m = meta[k]
    ax.set_xscale("log")
    ax.set_title(LABEL[k], fontsize=7.5, pad=2.5)
    ax.text(0.97, 0.97, f"$N$ = {m['N_gt10']:,.0f} cm$^{{-3}}$\nPM$_1$ = {m['PM1']:.1f} $\\mu$g m$^{{-3}}$\n"
            f"$\\chi$ = {m['chi_species']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
            linespacing=1.15)
    ax.set_xlim(8, 5000)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 0.4, 0.8, 1.2])
for ax in axs[1]:
    ax.set_xlabel("Dry diameter (nm)")
for ax in axs[:, 0]:
    ax.set_ylabel("Hygroscopicity $\\kappa$")
cax = fig.add_axes([0.92, 0.115, 0.014, 0.815])
cb = fig.colorbar(im, cax=cax)
cb.set_label("d$N$/dlog$_{10}D$ per $\\kappa$ bin (cm$^{-3}$)", fontsize=7)
save(fig, "example_states")
