"""Recipes: the settings of the scenarios.

A recipe is a dict of settings (P) that the driver reads, and a set of overrides of module
constants. "library" holds the settings of PartMC-TrajLib. "plain" has all of them off. It is the
starting point that "library" changes, so the constants in the modules regimes, sources and
partmc_io are those of the library only after the recipe is applied. A JSON file given with
--recipe-file overrides single settings of the chosen recipe, for tests.

Settings:
  env           "ranges": the environment of a leg is drawn from the ranges of its class;
                "traj": it is that of the parcel's ERA5 trajectory (regimes._trajectory_env)
  gas_model     "partner" or "drawn" (partmc_io, gas model "drawn")
  gas_split     with "drawn": separate levels for CO, ozone, reactive nitrogen and ammonia,
                and wider ranges of the reactive gases (partmc_io.GAS_REACTIVE_RANGE)
  nuc_factor    class: factor on the nucleation coefficient
  aloft_back    class: probability that a leg of this class dilutes with air from aloft (a
                drawn seed population with a broad Aitken mode) instead of a pool state
  aloft_init    class: probability that a parcel whose first leg is in this class starts
                from air from aloft
  aloft_ait, aloft_acc   factors on the seed's Aitken and accumulation numbers in that air
  aloft_dg, aloft_ls     range of the Aitken diameter (m) and log10 of the geometric standard
                deviation of the Aitken mode in that air (None: as the seed)
  seed_org      range of the organic mass fraction of the main particle type of a seed, drawn
                per parcel (None: the fixed composition of sources.SEEDS)
  share_conc    total Dirichlet concentration of the source shares (None: 4 per source)
  fire_pm_co    range of the mass ratio of particle to CO emission of fires, which then sets
                their VOC and CO emission (None: drawn independently)
  cross         class: {partner class: probability} that a leg of this class dilutes with a
                pool state of another class (entrainment, long-range transport)
  smoke         aged smoke particles in the "remote" seed, and so in the air from aloft: dict
                with share (of the accumulation-mode number, before normalization), prob
                (that a seed has them) and bc (mass fraction of BC). Their source name has
                "biomass" in it.
  loft          rain when a parcel enters the free troposphere from another class: dict with
                prob and e_act (range of the removed fraction of activated particles)
  set           overrides of module constants, "module.NAME.key.key": value
"""
import copy
import importlib
import json

PLAIN = dict(env="ranges", gas_model="partner", gas_split=False, nuc_factor={}, aloft_back={},
             aloft_init={}, aloft_ait=1.0, aloft_acc=1.0, aloft_dg=None, aloft_ls=None, seed_org=None,
             share_conc=None, fire_pm_co=None, cross={},
             smoke=None, loft=None, set={})

LIBRARY = dict(
    PLAIN, env="traj", gas_model="drawn", gas_split=True,
    nuc_factor={"free_troposphere": 0.01, "aged_remote": 0.01, "marine": 0.01, "polar": 0.02},
    aloft_back={"free_troposphere": 0.6}, aloft_init={"free_troposphere": 0.6},
    aloft_ait=5.0, aloft_acc=0.4, aloft_dg=(30e-9, 60e-9), aloft_ls=0.28,
    cross={"marine": {"free_troposphere": 0.5, "polluted_continental": 0.04,
                      "biomass_burning": 0.04},
           "polar": {"free_troposphere": 0.4, "polluted_continental": 0.03},
           "free_troposphere": {"biomass_burning": 0.12, "polluted_continental": 0.10}},
    smoke=dict(share=0.3, prob=0.35, bc=0.02),
    seed_org=(0.02, 0.7), share_conc=4.0, fire_pm_co=(0.05, 0.3),
    set={
        # CO baselines (ppb) before the class factor
        "partmc_io.CO_SOUTH": 50.0, "partmc_io.CO_NORTH": 108.0,
        # background number at 100 % scale (m-3)
        "regimes.REGIMES.marine.back_n100": (1e7, 6e8),
        "regimes.REGIMES.polar.back_n100": (1e6, 2e8),
        "regimes.REGIMES.free_troposphere.back_n100": (5e6, 1.5e9),
        # primary particle flux (kg m-2 s-1)
        "regimes.REGIMES.marine.pm_flux": (3e-12, 1e-9),
        "regimes.REGIMES.dust.pm_flux": (1e-11, 2e-8),
        "regimes.REGIMES.urban.pm_flux": (3e-11, 3e-9),
        "regimes.REGIMES.marine.shares": {"sea_spray_jet": 0.97, "sea_spray_film": 0.03},
        "sources.SOURCES.sea_spray_jet.comp": {"Cl": 0.575, "Na": 0.32, "SO4": 0.078,
                                               "Ca": 0.012, "OC": 0.015},
        # factors on the gas emissions of the urban template
        "regimes.REGIMES.forest.gas.bio": (0.05, 2.0),
        "regimes.REGIMES.forest.gas.isop": (0.3, 10.0),
        "regimes.REGIMES.forest.gas.nox": (5e-4, 0.03),
        "regimes.REGIMES.polluted_continental.gas.nox": (0.015, 0.4),
        "regimes.REGIMES.dust.gas.nox": (2e-4, 0.05),
        "regimes.REGIMES.coastal_shipping.gas.nox": (5e-4, 0.1),
        "regimes.REGIMES.marine.gas.nox": (3e-5, 0.002),
        "regimes.REGIMES.polar.gas.nox": (3e-5, 0.003),
    })

RECIPES = {"library": LIBRARY, "plain": PLAIN}
P = copy.deepcopy(PLAIN)       # the settings in use


def use(name="library", path=None):
    """Choose a recipe, with the overrides of a JSON file, and apply it. Call once, before
    any scenario is drawn."""
    P.clear()
    P.update(copy.deepcopy(RECIPES[name]))
    if path:
        with open(path) as f:
            own = json.load(f)
        own["set"] = {**P["set"], **own.get("set", {})}     # its overrides add to the recipe's
        unknown = set(own) - set(PLAIN)
        if unknown:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
        P.update(own)
    _apply()
    return P


def restore(settings):
    """Apply the settings that an ensemble recorded (options.json, recipe_settings), so that a
    replay uses the same constants. None or empty: "plain"."""
    P.clear()
    P.update({**copy.deepcopy(PLAIN), **(settings or {})})
    _apply()


def _apply():
    """Carry out the settings that change module constants."""
    if P["smoke"]:
        from . import sources
        k = P["smoke"]
        bc = k.get("bc", 0.02)
        comp = {"OC": 0.60 - bc, "BC": bc, "SO4": 0.17, "NH4": 0.06, "NO3": 0.03, "API1": 0.10,
                "ARO1": 0.04}
        sources.SEEDS["remote"] = [t for t in sources.SEEDS["remote"] if len(t) < 6] + [
            (k["share"], comp, 10.0, "acc", k["prob"], "biomass_burning_aged")]
    for key, value in P["set"].items():
        mod, *keys = key.split(".")
        obj = importlib.import_module("scenlib." + mod)
        value = tuple(value) if isinstance(value, list) else value
        if len(keys) == 1:
            setattr(obj, keys[0], value)
            continue
        target = getattr(obj, keys[0])
        for k in keys[1:-1]:
            target = target[k]
        target[keys[-1]] = value
