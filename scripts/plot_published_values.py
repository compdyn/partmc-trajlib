"""Where the published values fall within the library's distribution of the same quantity."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, WIDTH, save, style

style()
p = pd.read_csv(os.path.join(DATA, "published_values.csv"))
NAME = {"N50": "Number > 50 nm", "N100": "Number > 100 nm", "total_number": "Total number",
        "N100_over_Ntot": "Number > 100 nm / total", "aitken_mode_number": "Aitken-mode number",
        "accumulation_mode_number": "Accumulation-mode number", "aitken_mode_diameter": "Aitken-mode diameter",
        "accumulation_mode_diameter": "Accumulation-mode diameter", "hoppel_minimum_diameter": "Diameter of the minimum between the modes",
        "CCN_0.2pct": "CCN at 0.2 %", "HTDMA_Gf_NH": "Growth factor, nearly hydrophobic",
        "HTDMA_Gf_LH": "Growth factor, less hygroscopic", "HTDMA_Gf_MH": "Growth factor, more hygroscopic",
        "HTDMA_LH_number_fraction": "Less-hygroscopic number fraction", "rBC_number_fraction": "rBC-containing number fraction",
        "rBC_count_median_diameter": "rBC count median diameter", "rBC_mass_median_diameter": "rBC mass median diameter",
        "rBC_mean_mass_diameter": "rBC diameter of mean mass", "mixing_state_index_chi": "Mixing state index $\\chi$",
        "sea_salt_mass": "Sea-salt mass", "fine_dust_mass": "Fine dust mass", "dust_number_fraction": "Dust number fraction",
        "sea_spray_number_fraction": "Sea-spray number fraction"}
order = list(NAME)
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(WIDTH, 4.6), gridspec_kw=dict(left=0.345, right=0.90, top=0.93, bottom=0.1))
ax.axvspan(0.05, 0.95, color="#dbe9f6", lw=0)
ax.axvspan(0.01, 0.05, color="#f0f4f8", lw=0)
ax.axvspan(0.95, 0.99, color="#f0f4f8", lw=0)
tr = lambda r: np.log10(r / (1 - r))                       # logit axis: resolves the tails


def tx(r):
    return np.clip(r, 0.002, 0.998)


col = {"in": "#1f5fa8", "tail": "#e08a1e", "outside": "#c1272d"}
for i, qn in enumerate(order):
    g = p[p.quantity == qn]
    y = len(order) - 1 - i
    for v in ("in", "tail", "outside"):
        s = g[g.verdict == v]
        ax.plot(tx(s["rank"]), y + rng.uniform(-0.22, 0.22, len(s)), "o", ms=3.2, mfc=col[v], mec="white", mew=0.3)
    ax.text(1.012, y, f"{len(g)}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5)
ax.set_xscale("logit")
ax.set_xlim(0.002, 0.998)
ax.set_xticks([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
ax.set_xticklabels(["1", "5", "25", "50", "75", "95", "99"])
ax.minorticks_off()
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAME[k] for k in order[::-1]])
ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlabel("Percentile of the published value within the library's distribution of the same quantity")
ax.text(1.012, len(order) - 0.35, "values", transform=ax.get_yaxis_transform(), fontsize=6.5, va="bottom")
for v, lab in (("in", "inside the 5th–95th percentile range"), ("tail", "inside the 1st–99th"), ("outside", "outside")):
    ax.plot([], [], "o", ms=4, mfc=col[v], mec="white", mew=0.3, label=lab)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=7, handletextpad=0.2, columnspacing=1.2)
save(fig, "published_values")
