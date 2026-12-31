"""Schematic of the files of the release and of how a state is found in them."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import WIDTH, save, style

style()
fig = plt.figure(figsize=(WIDTH, 2.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")
MONO = dict(family="DejaVu Sans Mono", fontsize=6.3)


def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec="0.35", lw=0.8))
    ax.text(x + 1.0, y + h - 1.0, title, va="top", fontsize=7.5, fontweight="bold")
    for i, (a, b) in enumerate(lines):
        ax.text(x + 1.2, y + h - 4.4 - i * 2.55, a, va="top", **MONO)
        if b:
            ax.text(x + w - 1.0, y + h - 4.4 - i * 2.55, b, va="top", ha="right", fontsize=6.3, color="0.3")


def arrow(p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color="0.2",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))


box(1.5, 9.0, 27.5, 31.0, "Index: one row per state", [
    ("state_id", ""), ("file, row", "where the state is"), ("ens, pid, seg, leg", "parcel and time"),
    ("regime, parcel_regime", "air-mass class"), ("variant, sibling_of", "base or sibling"),
    ("split", "train or test"), ("w_airmass", "air-mass weight"), ("depth", "generation depth"),
    ("temperature, ...", "environment"), ("N_tot, PM1, CCN_0.3, ...", "diagnostics")], "#eef3f8")
ax.text(15.2, 5.6, "index.parquet\n366,722 rows, 72 columns", ha="center", va="top", fontsize=6.5, linespacing=1.2)

box(36.0, 22.0, 30.0, 18.0, "states/  (one row per state)", [
    ("<all columns of the index>", ""), ("gas_mixing_ratio", "(states, 77), ppb"),
    ("particle_start", "first particle"), ("n_particles", "number of particles")], "#f6efe3")
box(36.0, 9.0, 30.0, 10.5, "species/, gas_species/", [
    ("name, density, kappa,", ""), ("molec_weight, num_ions", "20 species")], "#f1f1f1")
ax.text(51.0, 5.6, "trajlib_ensNN_VARIANT.h5\n48 files: 16 ensembles, 3 variants", ha="center", va="top", fontsize=6.5,
        linespacing=1.2)
box(72.5, 9.0, 26.0, 31.0, "particles/  (all states, in order)", [
    ("mass", "(particles, 20), kg"), ("num_conc", "(particles), m$^{-3}$")], "#e8f1e6")
# the slice of one state in the particle arrays
x0, y0, w, h = 75.0, 11.0, 21.0, 16.5
for k in range(11):
    ax.add_patch(Rectangle((x0, y0 + k * h / 11), w, h / 11, fc="white", ec="0.7", lw=0.3))
ax.add_patch(Rectangle((x0, y0 + 4 * h / 11), w, 3 * h / 11, fc="#9cc59a", ec="0.2", lw=0.7))
ax.text(x0 + w / 2, y0 + 5.5 * h / 11, "the particles of one state:\nrows particle_start to\nparticle_start + n_particles",
        ha="center", va="center", fontsize=6.0, linespacing=1.05)
ax.text(x0 + w / 2, y0 + h + 0.5, "about 9,000 computational particles per state", ha="center", va="bottom", fontsize=6.0)
arrow((29.3, 33.4), (35.7, 33.4))
ax.text(32.5, 34.2, "file,\nrow", ha="center", va="bottom", fontsize=6.3, linespacing=1.0)
arrow((66.3, 26.6), (74.7, y0 + 5.5 * h / 11), rad=-0.15)
save(fig, "release_layout")
