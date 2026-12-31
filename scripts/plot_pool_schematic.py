"""Schematic of an ensemble: parcels in lanes, reuse of their states through the pool,
generation depth, and the independent ensembles of the training and test splits."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import COLOR, WIDTH, save, style

style()
fig = plt.figure(figsize=(WIDTH, 3.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 43.5)
ax.axis("off")
ax.text(1.0, 42.8, "(a)", fontsize=9, fontweight="bold", va="top")
ax.text(5.0, 42.8, "One ensemble: parcels run side by side and reuse each other's states", fontsize=8, va="top")

X0, X1 = 9.0, 66.0
LY = [33.5, 27.5, 21.5, 15.5]          # lanes
H = 3.6
SEG = 3.0                              # width of one 6-h segment
# parcels: (lane, start, [(class, segments), ...], depth)
P = [(0, 0, [("forest", 3), ("polluted_continental", 2)], 0),
     (1, 0, [("marine", 6)], 0),
     (2, 0, [("free_troposphere", 4)], 0),
     (3, 0, [("urban", 2), ("coastal_shipping", 2)], 0),
     (0, 5.4, [("marine", 4), ("free_troposphere", 3)], 1),
     (2, 4.4, [("dust", 3), ("free_troposphere", 4)], 1),
     (3, 4.4, [("polluted_continental", 3), ("forest", 4)], 1),
     (1, 6.4, [("coastal_shipping", 2), ("marine", 5)], 2),
     (0, 12.8, [("forest", 5)], 3),
     (2, 11.8, [("marine", 6)], 2),
     (3, 11.8, [("free_troposphere", 6)], 2),
     (1, 13.8, [("biomass_burning", 2), ("forest", 2)], 3)]
xs = lambda s: X0 + s * SEG


def box(lane, start, legs, depth):
    s = start
    for cls, n in legs:
        for k in range(n):
            ax.add_patch(Rectangle((xs(s + k), LY[lane]), SEG, H, fc=COLOR[cls], ec="white", lw=0.7, zorder=2))
        s += n
    ax.add_patch(Rectangle((xs(start), LY[lane]), SEG * (s - start), H, fc="none",
                           ec="0.15", lw=0.9, zorder=3))
    ax.text(xs(start) + 0.5, LY[lane] + H + 0.25, f"depth {depth}", fontsize=6, va="bottom", ha="left",
            color="0.15" if depth >= 2 else "0.45", fontweight="bold" if depth >= 2 else "normal")
    return s


for p in P:
    box(*p)
for i, y in enumerate(LY):
    ax.text(X0 - 1.0, y + H / 2, f"lane {i + 1}" if i < 3 else "lane 128", ha="right", va="center", fontsize=7)
ax.text(X0 - 3.0, LY[3] + H + 1.35, "...", ha="center", va="center", fontsize=9)


def arrow(p, q, color, rad, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=6, shrinkA=0,
                                 shrinkB=0))


CI, CP = "#111111", "#b5367a"
# initial states (solid) and partners (dashed): from the end of a finished segment to a later start
arrow((xs(3), LY[1] + H), (xs(5.4), LY[0]), CI, -0.15)                # lane 2 seg 3 -> parcel 5 start
arrow((xs(4), LY[3] + H), (xs(4.4), LY[2]), CI, -0.2)
arrow((xs(2), LY[2]), (xs(4.4) + 0.2, LY[3] + H), CI, -0.2)
arrow((xs(6), LY[1]), (xs(7.4), LY[2] + H), CP, 0.15, ls=(0, (2.5, 1.5)))   # partner at a leg start
arrow((xs(5.9), LY[0]), (xs(6.4) + 0.3, LY[1] + H), CI, 0.3)
arrow((xs(9.9), LY[0]), (xs(9.0), LY[1] + H), CP, 0.1, ls=(0, (2.5, 1.5)))
arrow((xs(11), LY[1] + H), (xs(12.8), LY[0]), CI, -0.15)
arrow((xs(11.4), LY[3] + H), (xs(11.8), LY[2]), CI, -0.25)
arrow((xs(10.4), LY[2]), (xs(11.8), LY[3] + H), CI, 0.2)
arrow((xs(12.4), LY[0]), (xs(13.8) + 0.2, LY[1] + H), CI, 0.2)
arrow((xs(14.8), LY[2] + H), (xs(15.8), LY[1]), CP, 0.15, ls=(0, (2.5, 1.5)))
# axis of simulation order
ax.annotate("", xy=(X1 + 1.5, 12.6), xytext=(X0, 12.6), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.3"))
ax.text((X0 + X1) / 2, 11.6, "order of simulation; one box is a 6-h segment, and its states enter the pool when it ends",
        ha="center", va="top", fontsize=6.5)
# legend
yl = 6.2
arrow((3, yl), (8, yl), CI, 0)
ax.text(8.8, yl, "initial state of a new parcel", va="center", fontsize=6.5)
arrow((34, yl), (39, yl), CP, 0, ls=(0, (2.5, 1.5)))
ax.text(39.8, yl, "partner of a leg", va="center", fontsize=6.5)
ax.text(3, 2.8, "depth = 0 for a parcel started from prescribed modes, else 1 + the largest depth among its initial state"
        " and partners.\nThe library keeps the states of depth 2 or more.", va="center", fontsize=6.5, linespacing=1.15)

# ------------------------------------------------------------------ ensembles
ax.plot([70, 70], [1, 40], color="0.75", lw=0.6)
ax.text(71.5, 42.8, "(b)", fontsize=9, fontweight="bold", va="top")
ax.text(75.5, 42.8, "16 independent ensembles", fontsize=8, va="top")
test = {4, 8, 12, 16}
for k in range(16):
    e = 1 + k
    cx, cy = 73.0 + (k % 4) * 6.4, 33.2 - (k // 4) * 5.6
    t = e in test
    ax.add_patch(FancyBboxPatch((cx, cy), 5.2, 4.0, boxstyle="round,pad=0.1,rounding_size=0.6",
                                fc="#f6c9a0" if t else "#cfe0f3", ec="#b3611a" if t else "#3a6ea5", lw=0.8))
    ax.text(cx + 2.6, cy + 2.0, str(e), ha="center", va="center", fontsize=7)
ax.add_patch(Rectangle((73.0, 9.0), 2.2, 1.7, fc="#cfe0f3", ec="#3a6ea5", lw=0.8))
ax.text(76.0, 9.85, "training (12 ensembles)", va="center", fontsize=6.5)
ax.add_patch(Rectangle((73.0, 6.2), 2.2, 1.7, fc="#f6c9a0", ec="#b3611a", lw=0.8))
ax.text(76.0, 7.05, "test (4 ensembles)", va="center", fontsize=6.5)
ax.text(73.0, 3.2, "No state passes from one\nensemble to another.", va="center", fontsize=6.5, linespacing=1.15)
save(fig, "pool_schematic")
