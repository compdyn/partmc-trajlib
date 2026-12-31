"""The known limits of the library against the ATom and ARM observations, one row for each cause:
aged smoke in remote air near the surface, the air from aloft in the lower free troposphere, and
the particle deposition over land, with the limited range of the hygroscopicity."""
import matplotlib.pyplot as plt
import numpy as np

from common import C_LIB, C_OBS, WIDTH, load, panel, save, style

style()
B = load("biases.npz")
q = B["qgrid"]
dm = B["dmid"] * 1e9
DASH, DOT = (0, (4, 2)), (0, (1, 1))
fig = plt.figure(figsize=(WIDTH, 7.6))
X = [0.085, 0.415, 0.735]
Y = [0.735, 0.405, 0.075]
W, H = 0.25, 0.20
axes = [[fig.add_axes([x, y, W, H]) for x in X] for y in Y]
for y, s in zip(Y, ("Remote air near the surface: too little aged smoke",
                    "Lower free troposphere: too much aerosol from the prescribed air from aloft",
                    "Over land: fast particle deposition at night (g, h). Composition: upper limit of $\\kappa$ (i)")):
    fig.text(0.02, y + H + 0.037, s, fontsize=8.5, fontweight="bold", va="bottom")
for k, ax in enumerate(np.ravel(axes)):
    panel(ax, "abcdefghi"[k], x=-0.17, y=1.06)


def spec(ax, i, title):
    for key, c, lab in ((f"spec_atom_{i}", C_OBS, "ATom"), (f"spec_librem_{i}", C_LIB, "library")):
        s = np.array(B[key], float)
        bad = s[1] < 0.2 * np.minimum(np.roll(s[1], 1), np.roll(s[1], -1))      # an empty bin where two instruments join
        s[:, bad] = np.nan
        s = np.maximum(s, 1e-2)
        ax.fill_between(dm, s[0], s[2], color=c, alpha=0.18, lw=0)
        ax.plot(dm, s[1], color=c, lw=1.4, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 1500)
    ax.set_ylim(0.5, 3e3)
    ax.set_xlabel("Dry diameter (nm)")
    ax.set_title(title, fontsize=7.5, pad=3)


def cdf(ax, curves, xlabel, xlim, logx=False):
    for key, c, ls in curves:
        ax.plot(B[key], q, color=c, ls=ls, lw=1.3)
    if logx:
        ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel, fontsize=7.5)
    ax.set_ylabel("Cumulative share", labelpad=1)


def key(ax, entries, **kw):
    for lab, c, ls in entries:
        ax.plot([], [], color=c, ls=ls, lw=1.3, label=lab)
    ax.legend(fontsize=6.5, handlelength=2.0, borderaxespad=0.2, labelspacing=0.3, **kw)


# remote air near the surface
a, b, c = axes[0]
spec(a, 0, "> 900 hPa")
a.set_ylabel("d$N$/dlog$_{10}D$ (cm$^{-3}$, STP)")
a.legend(loc="lower center", fontsize=7, handlelength=1.4)
cdf(b, [("q_f_bb_atom_0", C_OBS, "-"), ("q_f_bb_librem_0", C_LIB, "-")], "Share of smoke particles\n(200–1000 nm)", (0, 1))
cdf(c, [("q_bc_sp2_atom_0", C_OBS, "-"), ("q_bc_sp2_relrem_0", C_LIB, "-")], "BC mass (ng m$^{-3}$, STP)", (0.03, 1e3), logx=True)
for ax in (b, c):
    ax.set_title("> 900 hPa", fontsize=7.5, pad=3)
# lower free troposphere
a, b, c = axes[1]
spec(a, 1, "750–900 hPa")
a.set_ylabel("d$N$/dlog$_{10}D$ (cm$^{-3}$, STP)")
spec(b, 2, "650–750 hPa")
cdf(c, [("q_nr_mass_atom_1", C_OBS, DASH), ("q_nr_mass_relrem_1", C_LIB, DASH), ("q_nr_mass_atom_2", C_OBS, "-"),
        ("q_nr_mass_relrem_2", C_LIB, "-")], "Non-refractory mass (µg m$^{-3}$, STP)", (0.02, 20), logx=True)
key(c, [("750–900 hPa", "0.4", DASH), ("650–750 hPa", "0.4", "-")], loc="upper left")
# over land, and composition
a, b, c = axes[2]
cdf(a, [x for s, ls in (("SGP", "-"), ("COR", DOT), ("MAO", DASH))
        for x in ((f"q_N_ait_arm_{s}", C_OBS, ls), (f"q_N_ait_area_{s}", C_LIB, ls))],
    "Aitken-mode number (cm$^{-3}$, STP)", (10, 3e4), logx=True)
key(a, [("SGP", "0.4", "-"), ("COR", "0.4", DOT), ("MAO", "0.4", DASH)], loc="upper left")
cdf(b, [("q_N_ait_arm_MAO", C_OBS, DASH), ("q_N_ait_dep_orig", C_LIB, "-"), ("q_N_ait_dep_low", "#e08a1e", "-")],
    "Aitken-mode number (cm$^{-3}$, STP)", (10, 3e4), logx=True)
key(b, [("MAO", C_OBS, DASH), ("forest states", C_LIB, "-"), ("slower\ndeposition", "#e08a1e", "-")], loc="upper left")
cdf(c, [("q_kappa_nr_ams_atom_0", C_OBS, "-"), ("q_kappa_nr_ams_relrem_0", C_LIB, "-"), ("q_kappa_nr_ams_atom_1", C_OBS, DASH),
        ("q_kappa_nr_ams_relrem_1", C_LIB, DASH)], "$\\kappa$ of the non-refractory\nsubmicron material", (0, 0.95))
key(c, [("> 900 hPa", "0.4", "-"), ("750–900 hPa", "0.4", DASH)], loc="upper left")
save(fig, "biases")
