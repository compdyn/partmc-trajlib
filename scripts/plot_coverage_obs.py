"""Share of the observed samples that have a state of the release within the matching
tolerance and within twice the tolerance: ATom by pressure band, and the ARM sites. The bars use
the states of all air-mass classes in the pressure range, as plot_old_new.py does; the marks at the
ARM sites are for the states of the classes that occur at the site."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, WIDTH, save, style

style()
c = pd.read_csv(os.path.join(DATA, "coverage_obs.csv")).set_index("set")
NAMES = {"SGP": "SGP, Oklahoma (rural continental)", "ENA": "ENA, Azores (marine)",
         "ASI": "ASI, Ascension Island (marine, smoke)", "MAO": "MAO, Amazon (forest)",
         "MOS": "MOS, central Arctic (sea ice)", "ANX": "ANX, Norwegian coast",
         "COR": "COR, Argentina (hills, 1.1 km)", "GUC": "GUC, Colorado (mountain, 2.9 km)"}
rows = [("ATom, > 900 hPa", "ATom, > 900 hPa", "rel"), ("ATom, 750-900 hPa", "ATom, 750–900 hPa", "rel"),
        ("ATom, 650-750 hPa", "ATom, 650–750 hPa", "rel")] + [(k, v, "rel") for k, v in NAMES.items()]
fig, ax = plt.subplots(figsize=(WIDTH, 3.3), gridspec_kw=dict(left=0.37, right=0.905, top=0.90, bottom=0.13))
y = np.arange(len(rows))[::-1].astype(float)
y[:3] += 0.6
for yi, (k, lab, col) in zip(y, rows):
    r = c.loc[k]
    ax.barh(yi, r[col + "2"], 0.66, color="#a6c8e6", ec="0.2", lw=0.5)
    ax.barh(yi, r[col + "1"], 0.66, color="#1f5fa8", ec="0.2", lw=0.5)
    if np.isfinite(r.relmatch1):
        ax.plot([r.relmatch1] * 2, [yi - 0.33, yi + 0.33], color="#f2a900", lw=2.0, solid_capstyle="butt")
    ax.text(1.012, yi, f"{r[col + '1']:.2f} / {r[col + '2']:.2f}", va="center", fontsize=6.8)
    ax.text(-0.012, yi, f"{lab}  ($n$ = {int(r.n_obs):,})", va="center", ha="right", fontsize=7.3)
ax.set_yticks([])
ax.set_xlim(0, 1)
ax.set_xlabel("Share of observed samples with a library state nearby")
ax.spines["left"].set_visible(False)
ax.barh(np.nan, 0, color="#1f5fa8", ec="0.2", lw=0.5, label="within the tolerance")
ax.barh(np.nan, 0, color="#a6c8e6", ec="0.2", lw=0.5, label="within twice the tolerance")
ax.plot([], [], color="#f2a900", lw=2.0, label="within the tolerance, classes of the site only")
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.42, 1.0), fontsize=7.3, handlelength=1.4)
ax.set_ylim(-0.6, y.max() + 0.6)
save(fig, "coverage_obs")
