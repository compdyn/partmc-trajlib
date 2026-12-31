"""Map of the surface air-mass classes with example back-trajectories, and the shares of the
classes in the air mass, among the parcels and among the states."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from common import CLASSES, COLOR, DATA, LABEL, WIDTH, load, panel, save, style, summary

style()
d = load("class_map.npz")
names = [str(x) for x in d["classes"]]
S = summary()
A = json.load(open(os.path.join(DATA, "airmass_share.json")))

fig = plt.figure(figsize=(WIDTH, 5.6))
ax = fig.add_axes([0.055, 0.44, 0.915, 0.53])
m = np.roll(d["map_jul"], 360, axis=1)                 # longitudes -180 ... 180
cm = ListedColormap([COLOR[c] for c in names])
ax.imshow(m, origin="lower", extent=(-180, 180, -90.25, 90.25), cmap=cm, vmin=-0.5, vmax=len(names) - 0.5,
          interpolation="nearest", aspect="auto", alpha=0.9)
for k, lab in zip("adcb", "1234"):
    lat, lon, cls = d[f"traj_{k}_lat"], d[f"traj_{k}_lon"], d[f"traj_{k}_cls"]
    lon = np.where(lon > 180, lon - 360, lon)
    for i in range(len(lat) - 1):
        if abs(lon[i + 1] - lon[i]) > 180:
            continue
        ft = names[cls[i]] == "free_troposphere"
        ax.plot(lon[i:i + 2], lat[i:i + 2], color="white", lw=3.0 if not ft else 2.0, solid_capstyle="round", zorder=3)
    for i in range(len(lat) - 1):
        if abs(lon[i + 1] - lon[i]) > 180:
            continue
        ft = names[cls[i]] == "free_troposphere"
        ax.plot(lon[i:i + 2], lat[i:i + 2], color="0.25" if ft else COLOR[names[cls[i]]], lw=0.9 if ft else 2.0,
                ls=(0, (2, 1)) if ft else "-", solid_capstyle="round", zorder=4)
    ax.plot(lon[-1], lat[-1], "o", ms=5, mfc="white", mec="black", mew=1.0, zorder=6)
    ax.annotate(lab, (lon[-1], lat[-1]), xytext=(5, 5), textcoords="offset points", fontsize=8, fontweight="bold",
                zorder=7, bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_xlim(-180, 180)
ax.set_ylim(-80, 85)
ax.set_xticks(range(-180, 181, 60))
ax.set_yticks(range(-60, 61, 30))
ax.set_xticklabels([f"{abs(v)}°{'W' if v < 0 else 'E' if v > 0 else ''}" for v in range(-180, 181, 60)])
ax.set_yticklabels([f"{abs(v)}°{'S' if v < 0 else 'N' if v > 0 else ''}" for v in range(-60, 61, 30)])
for sp in ax.spines.values():
    sp.set_visible(True)
panel(ax, "a", x=-0.025, y=1.0)

ax2 = fig.add_axes([0.2, 0.07, 0.42, 0.30])
order = CLASSES
air = dict(zip(A["classes"], A["arrival_share"]))
births = {c: S["parcels_by_arrival_class"].get(c, 0) / S["n_parcels_base"] for c in order + ["fresh_plume", "aged_remote"]}
nst = sum(S["by_class_base"].values())
states = {c: S["by_class_base"].get(c, 0) / nst for c in order + ["fresh_plume"]}
rows = order + ["fresh_plume", "aged_remote"]
y = np.arange(len(rows))[::-1]
h = 0.26
for i, c in enumerate(rows):
    if c in air:
        ax2.barh(y[i] + h, air[c], h, color=COLOR[c], ec="0.2", lw=0.4)
    ax2.barh(y[i], births[c], h, color=COLOR[c], ec="0.2", lw=0.4, hatch="////")
    if c in states:
        ax2.barh(y[i] - h, states[c], h, color=COLOR[c], ec="0.2", lw=0.4, hatch="....")
ax2.set_xscale("log")
ax2.set_xlim(5e-4, 1.0)
ax2.set_yticks(y)
ax2.set_yticklabels([LABEL[c] for c in rows])
ax2.set_xlabel("Share")
ax2.axhline(1.5, color="0.6", lw=0.5, ls=":")
from matplotlib.patches import Patch  # noqa: E402
ax2.legend(handles=[Patch(fc="0.8", ec="0.2", lw=0.4, label="of the air mass below 3 km\n(ERA5 trajectories)"),
                    Patch(fc="0.8", ec="0.2", lw=0.4, hatch="////", label="of the parcels (class of the\nlast leg, or stratum)"),
                    Patch(fc="0.8", ec="0.2", lw=0.4, hatch="....", label="of the base states\n(class of the state)")],
           loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7, handlelength=1.6, labelspacing=0.9)
panel(ax2, "b", x=-0.4, y=1.0)
save(fig, "class_map")
