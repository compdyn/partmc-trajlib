"""Shared settings of the paper figures: paths, style, class names and colours."""
import json
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
WIDTH = 6.9          # inches; the figures are drawn at the width of the text

CLASSES = ["urban", "polluted_continental", "forest", "biomass_burning", "dust", "coastal_shipping",
           "marine", "polar", "free_troposphere"]
STRATA = ["fresh_plume"]
LABEL = {"urban": "Urban", "polluted_continental": "Polluted continental", "forest": "Forest",
         "biomass_burning": "Biomass burning", "dust": "Dust", "coastal_shipping": "Coastal and shipping",
         "marine": "Marine", "polar": "Polar", "free_troposphere": "Free troposphere",
         "fresh_plume": "Fresh plume", "aged_remote": "Aged remote"}
SHORT = {"urban": "Urban", "polluted_continental": "Polluted\ncontinental", "forest": "Forest",
         "biomass_burning": "Biomass\nburning", "dust": "Dust", "coastal_shipping": "Coastal,\nshipping",
         "marine": "Marine", "polar": "Polar", "free_troposphere": "Free\ntroposphere",
         "fresh_plume": "Fresh\nplume"}
COLOR = {"urban": "#3b3b3b", "polluted_continental": "#c8553d", "forest": "#2e7d4f",
         "biomass_burning": "#e08a1e", "dust": "#d9b96a", "coastal_shipping": "#6fb1d6",
         "marine": "#1f5fa8", "polar": "#a99bd0", "free_troposphere": "#b9c2c9",
         "fresh_plume": "#b5367a", "aged_remote": "#3a9188"}
C_OBS = "#222222"        # observations
C_LIB = "#1f77b4"        # the library
C_OLD = "#d95f02"        # the urban-plume library
C_MODEL = "#7b3294"      # the global model


def style():
    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "lines.linewidth": 1.2, "pdf.fonttype": 42, "savefig.dpi": 200, "legend.frameon": False,
        "mathtext.default": "regular"})


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(FIGS, name + ".png"))
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter, x=-0.02, y=1.04, **kw):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom",
            ha="right", **kw)


def summary():
    return json.load(open(os.path.join(DATA, "library_summary.json")))


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=False)
