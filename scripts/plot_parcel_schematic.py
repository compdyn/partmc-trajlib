"""Schematic of one parcel: legs, segments, stored states, partners, events, and siblings."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

from common import COLOR, LABEL, WIDTH, save, style

style()
rng = np.random.default_rng(3)
fig = plt.figure(figsize=(WIDTH, 3.85))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 55.5)
ax.axis("off")

SPEC = {"sulfate": "#d1495b", "organic": "#66a182", "BC": "#222222", "sea salt": "#2e86ab", "dust": "#d9b96a"}


def pie(x, y, r, fr, ec="0.3"):
    a = 90.0
    for k, f in fr.items():
        if f > 0:
            ax.add_patch(Wedge((x, y), r, a, a + 360 * f, fc=SPEC[k], ec="none", zorder=5))
            a += 360 * f
    ax.add_patch(plt.Circle((x, y), r, fc="none", ec=ec, lw=0.4, zorder=6))


def population(x, y, kinds, n=9, R=2.6, label=None, ec="0.35"):
    """A small disc of particles drawn as pies of species mass fractions."""
    ax.add_patch(plt.Circle((x, y), R, fc="white", ec=ec, lw=0.8, zorder=4))
    for i in range(n):
        ang, rad = rng.uniform(0, 2 * np.pi), R * 0.7 * np.sqrt(rng.uniform())
        pie(x + rad * np.cos(ang), y + rad * np.sin(ang), rng.uniform(0.28, 0.5), kinds[rng.integers(len(kinds))])
    if label:
        ax.text(x, y - R - 0.6, label, ha="center", va="top", fontsize=6.5)


def arrow(p, q, color="0.25", lw=0.9, style_="-|>", rad=0.0, ls="-", z=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style_, mutation_scale=7, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ the legs of the parcel
X0, X1 = 14.0, 96.0
HOURS = 72
legs = [("polluted_continental", 18), ("coastal_shipping", 12), ("marine", 30), ("free_troposphere", 12)]
x = lambda h: X0 + (X1 - X0) * h / HOURS
YB, HB = 37.0, 5.0
ax.text(1.0, 54.6, "(a)", fontsize=9, fontweight="bold", va="top")
ax.text(5.0, 54.6, "One parcel: air-mass classes, weather and rain from a 10-day ERA5 back-trajectory",
        fontsize=8, va="top")
h0 = 0
for cls, dur in legs:
    ax.add_patch(Rectangle((x(h0), YB), x(h0 + dur) - x(h0), HB, fc=COLOR[cls], ec="white", lw=1.2, zorder=2))
    dark = cls in ("marine", "polluted_continental")
    ax.text(x(h0 + dur / 2), YB + HB / 2, LABEL[cls], ha="center", va="center", fontsize=7,
            color="white" if dark else "black", zorder=3)
    h0 += dur
ax.text(X0 - 1.0, YB + HB / 2, "Legs", ha="right", va="center", fontsize=7.5)
# segments and stored states
YT = 31.5
ax.plot([X0, X1], [YT, YT], color="0.2", lw=0.8, zorder=2)
for h in range(0, HOURS + 1, 6):
    ax.plot([x(h), x(h)], [YT - 0.8, YT + 0.8], color="0.2", lw=0.8, zorder=2)
    if h % 12 == 0:
        ax.text(x(h), YT - 1.4, f"{h}", ha="center", va="top", fontsize=6.5)
ax.text(X1 + 1.6, YT - 1.4, "h", ha="left", va="top", fontsize=6.5)
for h in range(3, HOURS + 1, 3):
    end = h % 6 == 0
    ax.plot(x(h), YT, "o", ms=3.6 if end else 3.0, mfc="#1f5fa8" if end else "white", mec="#1f5fa8",
            mew=0.8, zorder=8)
ax.text(X0 - 1.0, YT, "6-h segments", ha="right", va="center", fontsize=7.5)
ax.plot(x(9), 11.2, "o", ms=3.6, mfc="#1f5fa8", mec="#1f5fa8")
ax.text(x(9) + 1.0, 11.2, "stored state at the end of a segment (in the release)", va="center", fontsize=6.5)
ax.plot(x(50), 11.2, "o", ms=3.0, mfc="white", mec="#1f5fa8", mew=0.8)
ax.text(x(50) + 1.0, 11.2, "stored state at mid-segment", va="center", fontsize=6.5)

# emissions under each leg with a surface source
YE = 44.2
for (cls, dur), h_start, txt in zip(legs, np.cumsum([0] + [d for _, d in legs])[:-1],
                                    ["emissions: traffic, residential,\nindustry, cooking; gases",
                                     "ship exhaust,\nsea spray", "sea spray, DMS", "no emissions"]):
    xm = x(h_start + dur / 2)
    if cls != "free_troposphere":
        for dx in (-2.2, 0, 2.2):
            arrow((xm + dx, YB + HB + 4.6), (xm + dx, YB + HB + 0.4), color=COLOR[cls], lw=1.0)
    ax.text(xm, YE + 3.3, txt, ha="center", va="bottom", fontsize=6.3, color="0.15", linespacing=0.95)
ax.text(X0 - 1.0, YE + 1.0, "Emissions\nof the class", ha="right", va="center", fontsize=7.5,
        linespacing=0.95)
# events
for h, w, lab, col in ((40.5, 2.0, "rain", "#2b6cb0"), (58, 1.6, "cloud", "#7fa8d1")):
    ax.add_patch(Rectangle((x(h), YB - 0.5), x(h + w) - x(h), HB + 1.0, fc="none", ec=col, lw=1.0, hatch="////",
                           zorder=4))
    ax.text(x(h + w / 2), YB - 1.0, lab, ha="center", va="top", fontsize=6.5, color=col)

# ------------------------------------------------------------------ pool, initial state, partners
ax.add_patch(FancyBboxPatch((1.2, 12.4), 9.6, 12.0, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#f2f2f2",
                            ec="0.5", lw=0.8))
ax.text(6.0, 23.6, "Pool", ha="center", va="top", fontsize=7.5, fontweight="bold")
ax.text(6.0, 12.8, "states of\nearlier parcels", ha="center", va="bottom", fontsize=6.3, linespacing=0.95)
aged = [{"sulfate": .5, "organic": .45, "BC": .05}, {"sulfate": .3, "organic": .7}, {"sulfate": .75, "organic": .25},
        {"sulfate": .35, "organic": .45, "BC": .2}]
salt = [{"sea salt": .8, "sulfate": .2}, {"sulfate": .7, "organic": .3}, {"sea salt": .5, "sulfate": .3, "organic": .2}]
ft = [{"sulfate": .7, "organic": .3}, {"sulfate": .5, "organic": .5}, {"dust": .7, "sulfate": .3}]
population(4.0, 18.6, aged, n=7, R=1.9)
population(8.0, 18.9, salt, n=7, R=1.9)
YP = 20.3
arrow((10.9, 22.0), (x(0) - 0.3, YT - 0.6), rad=-0.2)
ax.text(5.6, 27.2, "initial state", ha="center", va="center", fontsize=6.5)
ax.text(x(8) - 3.4, YP, "Partner", ha="right", va="center", fontsize=7.5)
h0 = 0
for (cls, dur), kinds in zip(legs, [aged, salt, salt, ft]):
    xm = x(h0 + min(dur, 12) / 2 + 2)
    population(xm, YP, kinds, n=8, R=2.3)
    ax.plot([x(h0) + 0.3, x(h0 + dur) - 0.3], [YT - 5.3, YT - 5.3], color=COLOR[cls], lw=2.2, solid_capstyle="butt")
    arrow((xm, YP + 2.4), (xm, YT - 5.9), color=COLOR[cls], lw=1.1)
    h0 += dur
ax.text(x(36), 17.0, "one pool state per leg, usually of the class of the leg; the parcel dilutes with it;\n"
        "its particle number is scaled down to an amount drawn for the class", ha="center", va="top", fontsize=6.5,
        linespacing=1.0)

# ------------------------------------------------------------------ siblings
ax.plot([1, 99], [9.2, 9.2], color="0.75", lw=0.6)
ax.text(1.0, 8.3, "(b)", fontsize=9, fontweight="bold", va="top")
ax.text(5.0, 8.3, "Siblings: the same parcel replayed with another composition spread of the emitted "
        "particles", fontsize=8, va="top")
rows = [("base", [{"organic": .5, "BC": .5}, {"organic": .75, "BC": .25}, {"organic": .3, "BC": .7},
                  {"organic": .6, "BC": .4}, {"organic": .45, "BC": .55}]),
        ("internal-mixture sibling", [{"organic": .5, "BC": .5}] * 5),
        ("diverse sibling", [{"organic": .97, "BC": .03}, {"organic": .1, "BC": .9}, {"organic": .7, "BC": .3},
                             {"organic": 1.0}, {"organic": .2, "BC": .8}])]
for (lab, pies), xc, xs in zip(rows, (14.0, 33.0, 68.0), (19.5, 52.0, 80.0)):
    ax.text(xc, 4.0, lab, ha="left", va="center", fontsize=7)
    for j, fr in enumerate(pies):
        pie(xs + j * 1.9, 4.0, 0.75, fr)
ax.text(1.5, 4.0, "emitted diesel\nparticles", ha="left", va="center", fontsize=6.5, linespacing=0.95)
# species legend
for j, (k, c) in enumerate(SPEC.items()):
    ax.add_patch(plt.Circle((52 + j * 9.6, 1.0), 0.55, fc=c, ec="0.3", lw=0.3))
    ax.text(53 + j * 9.6, 1.0, k, va="center", fontsize=6.3)
save(fig, "parcel_schematic")
