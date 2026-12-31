"""Regimes and the sampling of parcel scenarios.

A regime fixes which source classes emit and the ranges of all scenario parameters. Within a
regime, parameters are drawn from a Latin hypercube (one design per regime, used in order), so
that a few hundred parcels per regime already cover the ranges evenly.

The recipe "library" (recipe.py) changes some of the ranges below. With it, the temperature,
humidity, pressure and mixing height come from the ERA5 trajectory of the parcel, and the ranges
of those quantities here are not used.
"""
import math

import numpy as np
from scipy.stats import qmc

from .recipe import P as RECIPE
from .sources import SEEDS, SOURCES

# Each regime:
#   weight         share of births with --class-weights equal (the library: airmass_sqrt)
#   seed           seed composition for the first generation (sources.SEEDS)
#   lat            latitude range (deg, absolute value; hemisphere drawn at random)
#   temp           daily mean temperature range (K); temp_amp: diurnal half-amplitude range (K)
#   pressure       range (Pa)
#   rh_max         range of the largest RH reached in the parcel's life
#   h_day, h_night mixing height ranges (m); h_fixed: no diurnal cycle
#   pm_flux        total primary aerosol mass flux range (kg m-2 s-1), log-uniform
#   shares         mean shares of the source classes in pm_flux (drawn from a Dirichlet)
#   optional       probability that a source class is in a parcel at all (default 1)
#   gas            ranges of the gas emission scales (log-uniform; 0 means none) relative to
#                  the templates in partmc_io (urban plume for anthropogenic species)
#   dil            dilution rate range (s-1), log-uniform
#   diurnal_emis   "traffic" or "flat"
#   emis_frac      range of the fraction of the parcel's life with emissions
#   seed_n_ait, seed_n_acc  seed Aitken and accumulation number ranges (m-3), log-uniform
#   so2_back       SO2 background and initial mixing ratio range (ppb), log-uniform
#   back_n100      range of the number concentration above 100 nm (m-3), log-uniform, that a
#                  pool state is scaled to (never up) when it is used as this regime's
#                  background or initial state: the partner gives the composition and mixing
#                  state, the receiving regime the amount
#   lifetime       parcel lifetime range (h), log-uniform (default LIFETIME_H)
#   t_output       output interval (s) for this regime (default: the ensemble's)
#   dominant       one source, drawn at random, has a share drawn from this range
REGIMES = {
    "urban": dict(
        weight=1, seed="continental", lat=(0, 60), temp=(265, 305), temp_amp=(2, 6),
        pressure=(95e3, 101.5e3), rh_max=(0.5, 0.97), h_day=(600, 2500), h_night=(80, 400),
        pm_flux=(3e-11, 1e-9),
        shares={"diesel": .30, "gasoline": .15, "cooking": .15, "residential": .20,
                "industry": .15, "road_dust": .05},
        gas=dict(nox=(0.3, 3), so2=(0.1, 3), nh3=(0.1, 2), voc=(0.3, 3), bio=(0.01, 0.2),
                 dms=(0, 0)),
        dil=(5e-6, 5e-5), diurnal_emis="traffic", emis_frac=(0.2, 1.0),
        seed_n_ait=(2000e6, 10000e6), seed_n_acc=(1000e6, 5000e6),
        so2_back=(1, 8),
        back_n100=(800e6, 4000e6)),
    "polluted_continental": dict(
        weight=1, seed="continental", lat=(0, 65), temp=(260, 305), temp_amp=(2, 7),
        pressure=(93e3, 101.5e3), rh_max=(0.4, 0.97), h_day=(800, 2500), h_night=(80, 400),
        pm_flux=(3e-12, 1e-10),
        shares={"residential": .30, "diesel": .20, "industry": .20, "biomass_burning": .10,
                "road_dust": .10, "gasoline": .10},
        gas=dict(nox=(0.03, 0.5), so2=(0.05, 2), nh3=(0.3, 5), voc=(0.05, 0.5),
                 bio=(0.2, 2), dms=(0, 0)),
        dil=(3e-6, 3e-5), diurnal_emis="flat", emis_frac=(0.2, 1.0),
        seed_n_ait=(1000e6, 5000e6), seed_n_acc=(1000e6, 4000e6),
        so2_back=(0.3, 3),
        back_n100=(500e6, 3000e6)),
    "forest": dict(
        weight=1, seed="continental", lat=(0, 65), temp=(268, 305), temp_amp=(2, 6),
        pressure=(90e3, 101.5e3), rh_max=(0.6, 0.97), h_day=(600, 2000), h_night=(80, 300),
        pm_flux=(1e-13, 1e-11),
        shares={"residential": .3, "biomass_burning": .3, "road_dust": .2, "diesel": .2},
        optional={"residential": .6, "biomass_burning": .4, "road_dust": .5, "diesel": .6},
        gas=dict(nox=(0.003, 0.05), so2=(0.001, 0.1), nh3=(0.01, 0.5), voc=(0.01, 0.1),
                 bio=(1, 10), dms=(0, 0)),
        dil=(2e-6, 2e-5), diurnal_emis="flat", emis_frac=(0.3, 1.0),
        seed_n_ait=(300e6, 2000e6), seed_n_acc=(300e6, 1500e6),
        so2_back=(0.03, 0.3),
        back_n100=(150e6, 1200e6)),
    "biomass_burning": dict(
        weight=1, seed="continental", lat=(0, 65), temp=(275, 308), temp_amp=(3, 8),
        pressure=(85e3, 101e3), rh_max=(0.2, 0.9), h_day=(1000, 3500), h_night=(100, 500),
        pm_flux=(1e-10, 1e-8),
        shares={"biomass_burning": .95, "residential": .05},
        gas=dict(nox=(0.05, 1), so2=(0.01, 0.2), nh3=(0.1, 2), voc=(0.3, 3), bio=(0.2, 2),
                 dms=(0, 0)),
        dil=(5e-6, 5e-5), diurnal_emis="flat", emis_frac=(0.05, 0.5),
        seed_n_ait=(500e6, 3000e6), seed_n_acc=(500e6, 3000e6),
        so2_back=(0.1, 1),
        back_n100=(300e6, 3000e6)),
    "marine": dict(
        weight=1, seed="marine", lat=(0, 60), temp=(272, 302), temp_amp=(0.3, 1.5),
        pressure=(99e3, 102e3), rh_max=(0.75, 0.97), h_day=(300, 1200), h_night=(250, 1100),
        pm_flux=(1e-11, 1e-9),
        shares={"sea_spray_jet": .95, "sea_spray_film": .05},
        gas=dict(nox=(0.0003, 0.003), so2=(0.0003, 0.005), nh3=(0.003, 0.03),
                 voc=(0.001, 0.01), bio=(0, 0), dms=(0.3, 3)),
        dil=(2e-6, 2e-5), diurnal_emis="flat", emis_frac=(0.5, 1.0),
        seed_n_ait=(50e6, 300e6), seed_n_acc=(30e6, 200e6),
        so2_back=(0.01, 0.05),
        back_n100=(30e6, 200e6)),
    "coastal_shipping": dict(
        weight=1, seed="marine", lat=(0, 60), temp=(272, 305), temp_amp=(0.5, 3),
        pressure=(99e3, 102e3), rh_max=(0.6, 0.97), h_day=(300, 1500), h_night=(200, 800),
        pm_flux=(3e-12, 3e-10),
        shares={"sea_spray_jet": .6, "sea_spray_film": .05, "shipping": .3, "industry": .05},
        optional={"shipping": .7, "industry": .4},
        gas=dict(nox=(0.01, 0.3), so2=(0.01, 0.5), nh3=(0.01, 0.2), voc=(0.01, 0.2),
                 bio=(0, 0), dms=(0.1, 1)),
        dil=(3e-6, 3e-5), diurnal_emis="flat", emis_frac=(0.3, 1.0),
        seed_n_ait=(200e6, 1500e6), seed_n_acc=(100e6, 800e6),
        so2_back=(0.05, 0.5),
        back_n100=(80e6, 600e6)),
    "dust": dict(
        weight=1, seed="dust", lat=(10, 45), temp=(280, 312), temp_amp=(5, 10),
        pressure=(88e3, 101e3), rh_max=(0.1, 0.6), h_day=(1500, 4000), h_night=(100, 500),
        pm_flux=(1e-10, 3e-8),
        shares={"desert_dust": .95, "road_dust": .03, "diesel": .02},
        optional={"road_dust": .5, "diesel": .5},
        gas=dict(nox=(0.003, 0.1), so2=(0.003, 0.1), nh3=(0.01, 0.3), voc=(0.003, 0.05),
                 bio=(0, 0), dms=(0, 0)),
        dil=(5e-6, 5e-5), diurnal_emis="flat", emis_frac=(0.1, 0.8),
        seed_n_ait=(300e6, 2000e6), seed_n_acc=(300e6, 1500e6),
        so2_back=(0.1, 1),
        back_n100=(200e6, 1500e6)),
    "polar": dict(
        weight=1, seed="arctic", lat=(60, 85), temp=(238, 275), temp_amp=(0.3, 2),
        pressure=(98e3, 102e3), rh_max=(0.7, 0.97), h_day=(100, 600), h_night=(80, 500),
        pm_flux=(1e-13, 3e-11),
        shares={"sea_spray_jet": .4, "sea_spray_film": .05, "residential": .25,
                "industry": .2, "shipping": .1},
        optional={"residential": .3, "industry": .3, "shipping": .3},
        gas=dict(nox=(0.0003, 0.01), so2=(0.001, 0.05), nh3=(0.001, 0.02),
                 voc=(0.001, 0.02), bio=(0, 0), dms=(0.03, 0.5)),
        dil=(1e-6, 1e-5), diurnal_emis="flat", emis_frac=(0.3, 1.0),
        seed_n_ait=(20e6, 200e6), seed_n_acc=(20e6, 150e6),
        so2_back=(0.01, 0.1),
        back_n100=(10e6, 150e6)),
    "free_troposphere": dict(
        weight=1, seed="remote", lat=(0, 70), temp=(245, 290), temp_amp=(0.2, 1),
        pressure=(65e3, 85e3), rh_max=(0.1, 0.95), h_fixed=(1000, 1000),
        pm_flux=(0, 0), shares={},
        gas=dict(nox=(0, 0), so2=(0, 0), nh3=(0, 0), voc=(0, 0), bio=(0, 0), dms=(0, 0)),
        dil=(1e-6, 1e-5), diurnal_emis="flat", emis_frac=(0, 0),
        seed_n_ait=(100e6, 1000e6), seed_n_acc=(50e6, 500e6),
        so2_back=(0.02, 0.2),
        back_n100=(30e6, 400e6)),
    # stratum: fresh plumes, a strong single-source plume diluting fast into regional air;
    # the first hours give near-source, externally mixed states (low chi)
    "fresh_plume": dict(
        weight=1, seed="continental", lat=(0, 60), temp=(265, 305), temp_amp=(2, 6),
        pressure=(93e3, 101.5e3), rh_max=(0.3, 0.95), h_day=(500, 2000), h_night=(80, 400),
        pm_flux=(3e-10, 1e-8), lifetime=(6.0, 12.0), t_output=3600, dominant=(0.7, 0.95),
        shares={"diesel": .2, "gasoline": .1, "cooking": .1, "residential": .15,
                "industry": .15, "shipping": .1, "biomass_burning": .2},
        gas=dict(nox=(0.3, 5), so2=(0.1, 5), nh3=(0.1, 2), voc=(0.3, 5), bio=(0.01, 0.3),
                 dms=(0, 0)),
        dil=(3e-5, 3e-4), diurnal_emis="flat", emis_frac=(0.5, 1.0),
        seed_n_ait=(500e6, 3000e6), seed_n_acc=(300e6, 2000e6),
        so2_back=(0.1, 3), back_n100=(100e6, 2000e6)),
    # stratum: aged remote air, long-lived parcels without emissions that start from any
    # regime's air and dilute slowly with remote air; gives very aged, internally mixed states
    "aged_remote": dict(
        weight=1, seed="remote", lat=(0, 80), temp=(240, 295), temp_amp=(0.2, 1),
        pressure=(60e3, 101e3), rh_max=(0.3, 0.95), h_fixed=(1000, 1000),
        pm_flux=(0, 0), shares={}, lifetime=(96.0, 240.0), t_output=21600,
        gas=dict(nox=(0, 0), so2=(0, 0), nh3=(0, 0), voc=(0, 0), bio=(0, 0), dms=(0, 0)),
        dil=(5e-7, 5e-6), diurnal_emis="flat", emis_frac=(0, 0),
        seed_n_ait=(50e6, 500e6), seed_n_acc=(30e6, 300e6),
        so2_back=(0.01, 0.1), back_n100=(10e6, 300e6)),
}

# Where a parcel's background air comes from: P(partner regime | parcel regime). Exchange
# follows physical pathways (regional air around a city, outflow to the coast, entrainment from
# the free troposphere, long-range transport aloft) instead of any regime with equal chance, so
# that species absent from a regime (sea salt inland, dust and BC over remote oceans) stay rare.
BACK_FROM = {
    "urban": {"urban": .15, "polluted_continental": .60, "forest": .10,
              "free_troposphere": .10, "biomass_burning": .05},
    "polluted_continental": {"polluted_continental": .55, "urban": .10, "forest": .15,
                             "free_troposphere": .10, "biomass_burning": .05, "dust": .05},
    "forest": {"forest": .60, "polluted_continental": .20, "biomass_burning": .05,
               "free_troposphere": .15},
    "biomass_burning": {"biomass_burning": .40, "forest": .30, "polluted_continental": .15,
                        "free_troposphere": .15},
    "marine": {"marine": .75, "coastal_shipping": .10, "free_troposphere": .10, "polar": .05},
    "coastal_shipping": {"coastal_shipping": .30, "marine": .40, "polluted_continental": .20,
                         "urban": .05, "free_troposphere": .05},
    "dust": {"dust": .60, "free_troposphere": .20, "polluted_continental": .20},
    "polar": {"polar": .70, "marine": .15, "free_troposphere": .15},
    "free_troposphere": {"free_troposphere": .50, "marine": .10, "polluted_continental": .10,
                         "forest": .10, "biomass_burning": .05, "dust": .10,
                         "aged_remote": .05},
    "fresh_plume": {"polluted_continental": .40, "forest": .20, "marine": .10,
                    "coastal_shipping": .10, "free_troposphere": .20},
    "aged_remote": {"free_troposphere": .50, "marine": .30, "polar": .15, "aged_remote": .05},
}
# Where a new parcel's initial air comes from (default: as its background). Aged remote parcels
# start from any regime's air, as continental outflow does.
INIT_FROM = dict(BACK_FROM)
INIT_FROM["aged_remote"] = {r: 1.0 for r in BACK_FROM if r not in ("aged_remote", "fresh_plume")}

# Legs and events (scenlib/history.py). A parcel is a sequence of legs; in each leg it is in one
# environment class, gets that class's emissions and meteorology, and mixes with one pool state
# of that class, fixed for the leg. The next leg's class is drawn from the parcel's own
# transition row, a sparse Dirichlet draw around BACK_FROM (without the class itself), so one
# marine parcel may meet coastal air and another only polar air. Strata keep one leg.
# (Used by the synthetic generator; the default is to resample real histories from the ERA5
# trajectory bank, traj_bank.py. Medians below are the bank's, with 12-h merging.)
EPISODE_H = {       # median leg length (h); log-normal with EPISODE_SIGMA
    "urban": 6, "polluted_continental": 12, "forest": 18, "biomass_burning": 6,
    "marine": 24, "coastal_shipping": 12, "dust": 12, "polar": 18, "free_troposphere": 24}
EPISODE_SIGMA = 0.6
ROW_CONCENTRATION = 1.0         # Dirichlet concentration of a parcel's transition row
# Classes whose sources are spread over the region a leg crosses, so that a parcel emits for
# the whole leg (leaving the region is a change of leg). Fires and dust uplift are patchy and
# episodic and keep their regime's emission fraction.
CONTINUOUS_EMIS = ("urban", "polluted_continental", "forest", "marine", "coastal_shipping",
                   "polar")
# Air-mass shares of the arrival classes in the boundary layer and lower free troposphere
# (0-3 km), from 10-day ERA5 back trajectories of 2022 (traj_stats). The strata (fresh plume,
# aged remote) are not in the measure.
AIRMASS = {"free_troposphere": 0.63, "marine": 0.20, "forest": 0.07, "coastal_shipping": 0.04,
           "polluted_continental": 0.02, "dust": 0.02, "polar": 0.01, "biomass_burning": 0.006,
           "urban": 0.001}
STRATA_SHARE = 0.05             # share of births of each stratum


def sampling_weights(regimes, kind):
    """Birth probabilities by class. "equal": the regimes' own weights. "airmass_sqrt": square
    root of the air-mass share (rare classes such as urban still get enough parcels to cover
    their states; each parcel carries an importance weight back to air mass), and each stratum
    STRATA_SHARE of births."""
    if kind == "equal":
        return {r: float(REGIMES[r]["weight"]) for r in regimes}
    if kind != "airmass_sqrt":
        raise ValueError(kind)
    strata = [r for r in regimes if r not in AIRMASS]
    main = [r for r in regimes if r in AIRMASS]
    root = {r: math.sqrt(AIRMASS[r]) for r in main}
    tot = sum(root.values())
    w = {r: (1.0 - STRATA_SHARE * len(strata)) * root[r] / tot for r in main}
    w.update({r: STRATA_SHARE for r in strata})
    return w


SINGLE_LEG = ("fresh_plume",)
# Rain and cloud events per day, by class. Rain: ERA5 trajectory statistics (wet points at
# 0.1 mm/h in or below 700 hPa, events per day in that class); urban and biomass burning as
# polluted continental, fresh plume and aged remote by their usual classes.
# Rain: activated particles removed (efficiency E_ACT), some interstitial ones (E_INT), soluble
# gases washed out (E_GAS), aqueous sulfate formed. Cloud: aqueous sulfate only.
RAIN_PER_DAY = {"urban": 0.34, "polluted_continental": 0.34, "forest": 0.34,
                "biomass_burning": 0.2, "marine": 0.46, "coastal_shipping": 0.5, "dust": 0.07,
                "polar": 0.43, "free_troposphere": 0.19, "fresh_plume": 0.1,
                "aged_remote": 0.3}
# Non-precipitating cloud events (1-3 h in cloud, aqueous sulfate on activated particles).
# Boundary-layer parcels under stratocumulus and cumulus pass through cloud many times a day;
# an event here stands for a few such passes, so the rates are a few per day in cloudy marine
# boundary layers and about one in continental ones (daytime cumulus).
CLOUD_PER_DAY = {"urban": 0.5, "polluted_continental": 0.7, "forest": 0.7,
                 "biomass_burning": 0.3, "marine": 2.0, "coastal_shipping": 1.5, "dust": 0.1,
                 "polar": 1.5, "free_troposphere": 0.4, "fresh_plume": 0.1,
                 "aged_remote": 0.5}
EVENT_H = (1.0, 3.0)            # event duration (h), uniform
SUPERSAT = {"marine": (0.001, 0.003), "coastal_shipping": (0.001, 0.004),
            "polar": (0.001, 0.004), "aged_remote": (0.001, 0.004)}
SUPERSAT_DEFAULT = (0.002, 0.006)
E_ACT = (0.4, 0.9)              # fraction of activated particles removed by a rain event
E_INT = (0.02, 0.2)             # fraction of the others removed
E_GAS = (0.5, 0.95)             # fraction of soluble gases removed
F_AQ = (0.2, 0.9)               # fraction of SO2 oxidised in cloud over an event (H2O2-limited)

# Parameters common to all regimes
LIFETIME_H = (12.0, 96.0)        # parcel lifetime range (h), log-uniform
BACK_SCALE = (0.2, 1.0)          # scale of the partner population used as background
INIT_SCALE = (0.1, 1.0)          # scale of the pool population used as initial state
ALPHA0_FACTOR = (0.3, 3.0)       # factor on each source's Dirichlet alpha0, log-uniform
NUC_PROB = 0.7                   # share of parcels with nucleation
NUC_COEFF = (1e-21, 1e-18)       # kinetic nucleation coefficient (m3 s-1), log-uniform
NUC_DIAM = 3e-9                  # diameter of new particles (m); survival from 1 nm
NUC_GROWTH = (1.0, 10.0)         # growth rate of new particles (nm/h), log-uniform
# Limits of the environment taken from the trajectories (recipe setting env = "traj"): K, Pa,
# relative humidity (above it is cloud, which events represent), mixing height (m)
ENV_TEMP, ENV_PRESSURE = (235.0, 312.0), (550e2, 1030e2)
ENV_RH, ENV_HEIGHT = (0.05, 0.97), (80.0, 4000.0)
SEED_DG_AIT = (2e-8, 5e-8)
SEED_DG_ACC = (8e-8, 2e-7)


def _lu(u, lo, hi):
    """Map u in [0, 1] to [lo, hi] uniformly in the logarithm (0 if hi is 0)."""
    if hi <= 0:
        return 0.0
    return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def _un(u, lo, hi):
    return lo + u * (hi - lo)


N_DIM = 40  # dimensions of the per-regime Latin hypercube (enough for all draws below)


class ScenarioSampler:
    """Draws scenarios for parcel births, one Latin hypercube per regime."""

    def __init__(self, seed, n_design=4096, regimes=None, class_weights="equal"):
        self.rng = np.random.default_rng(seed)
        self.regimes = regimes or list(REGIMES)
        self.weights = sampling_weights(self.regimes, class_weights)
        self.n_design = n_design
        self.designs = {}
        self.used = {}
        for i, r in enumerate(self.regimes):
            self.designs[r] = qmc.LatinHypercube(d=N_DIM, seed=seed * 101 + i).random(n_design)
            self.used[r] = 0

    def sample_parcel(self, seg_h, regime=None, events=True, bank=None):
        """A parcel with legs (history.synthetic_legs) and rain and cloud events.

        The parcel-level keys (life, start time, regime of the first leg) and the first leg's
        parameters are those of sample(); sc["legs"] holds one full parameter set per leg, with
        seg0 and nseg, the leg's first segment and number of segments."""
        from .history import synthetic_events, synthetic_legs, traj_legs
        first = self.sample(seg_h, regime)
        wet, hist = None, None
        if bank is not None and first["regime"] not in SINGLE_LEG:
            from .traj_bank import SEASONS, season_of_day
            # the real history ends at arrival: its season is that of the parcel's last day
            last_day = 1 + (first["start_day"] - 1 + int(first["lifetime_h"] // 24)) % 365
            legs, wet, hist = traj_legs(bank, self.rng, first["regime"], first["n_seg"], seg_h,
                                        season=SEASONS[season_of_day(last_day)])
            first["latitude"] = hist["arr_lat"]
        else:
            legs = synthetic_legs(self.rng, first["regime"], first["n_seg"], seg_h)
        sign = 1.0 if first["latitude"] >= 0 else -1.0
        sc = dict(first)
        if hist is not None:
            sc["history"] = {k: hist[k] for k in ("index", "arr_lat", "arr_lon", "arr_month",
                                                  "arr_zagl")}
        sc["legs"] = []
        for i, L in enumerate(legs):
            p = (dict(first) if i == 0 and L["regime"] == first["regime"]
                 else self.sample(seg_h, L["regime"]))
            lat = abs(first["latitude"]) if hist is not None else abs(p["latitude"])
            p.update(seg0=L["seg0"], nseg=L["n_seg"], start_hour=first["start_hour"],
                     start_day=first["start_day"], latitude=sign * lat)
            p["leg_h"] = L["n_seg"] * seg_h
            if L["regime"] in CONTINUOUS_EMIS:
                p["emis_frac"] = 1.0
            p["emis_h"] = p["emis_frac"] * p["leg_h"]
            for k in ("n_seg", "lifetime_h"):
                p.pop(k, None)
            sc["legs"].append(p)
        if hist is not None and RECIPE["env"] == "traj":
            self._trajectory_env(sc, bank, hist, seg_h)
        ev = synthetic_events(self.rng, legs, seg_h, wet) if events else {}
        sc["events"] = {str(k): v for k, v in ev.items()}
        return sc

    def _trajectory_env(self, sc, bank, hist, seg_h):
        """Take temperature, humidity, pressure, mixing height, day and local time from the
        parcel's own trajectory, so that they belong together, instead of from the ranges of
        the class. The daily cycle of temperature keeps its drawn amplitude, and the classes
        without a daily cycle keep their fixed mixing height."""
        from .partmc_io import sat_vapor_pressure
        if bank.env is None:
            bank.load_env()
        end = sc["lifetime_h"]
        local = (hist["arr_hour"] + hist["arr_lon"] / 15.0) % 24.0
        day = 1 + int(hist["arr_doy"] - 1 - math.ceil((end - local) / 24.0)) % 365
        sc["start_hour"], sc["start_day"] = int(local - end) % 24, day
        for leg in sc["legs"]:
            e = bank.leg_env(hist["index"], end - (leg["seg0"] + leg["nseg"]) * seg_h,
                             end - leg["seg0"] * seg_h)
            leg["start_hour"], leg["start_day"] = sc["start_hour"], sc["start_day"]
            leg["temp_mean"] = min(max(e["temp"], ENV_TEMP[0]), ENV_TEMP[1])
            leg["pressure"] = min(max(e["pressure"], ENV_PRESSURE[0]), ENV_PRESSURE[1])
            # the largest RH, at the lowest temperature, for which the RH at the mean
            # temperature is the mean RH of the trajectory
            t = leg["temp_mean"]
            rh = e["rh"] * sat_vapor_pressure(t) / sat_vapor_pressure(t - leg["temp_amp"])
            leg["rh_max"] = min(max(rh, ENV_RH[0]), ENV_RH[1])
            if "h_fixed" not in REGIMES[leg["regime"]]:
                leg["h_night"] = min(max(e["h_low"], ENV_HEIGHT[0]), ENV_HEIGHT[1])
                leg["h_day"] = min(max(e["h_high"], leg["h_night"]), ENV_HEIGHT[1])
        for k in ("temp_mean", "pressure", "rh_max", "h_day", "h_night"):
            sc[k] = sc["legs"][0][k]

    def draw_regime(self):
        w = np.array([self.weights[r] for r in self.regimes], dtype=float)
        return self.regimes[self.rng.choice(len(self.regimes), p=w / w.sum())]

    def airmass_weight(self, regime):
        """Importance weight of a parcel of this arrival class: its air-mass share over its
        sampling probability, so that weighted statistics are air-mass weighted. None for the
        strata, which are not part of the air-mass measure."""
        if regime not in AIRMASS:
            return None
        tot = sum(self.weights[r] for r in self.regimes)
        return AIRMASS[regime] / (self.weights[regime] / tot)

    def sample(self, seg_h, regime=None):
        """Return a scenario dict for a new parcel (lifetime a multiple of seg_h hours)."""
        r = regime or self.draw_regime()
        R = REGIMES[r]
        u = iter(self.designs[r][self.used[r] % self.n_design])
        self.used[r] += 1
        rng = self.rng
        sc = dict(regime=r)
        life = _lu(next(u), *R.get("lifetime", LIFETIME_H))
        if "t_output" in R:
            sc["t_output"] = R["t_output"]
        sc["n_seg"] = max(1, int(math.ceil(life / seg_h)))
        sc["lifetime_h"] = sc["n_seg"] * seg_h
        sc["emis_frac"] = _un(next(u), *R["emis_frac"])
        sc["emis_h"] = sc["emis_frac"] * sc["lifetime_h"]
        sc["start_hour"] = int(next(u) * 24) % 24
        sc["start_day"] = 1 + int(next(u) * 365) % 365
        lat = _un(next(u), *R["lat"])
        sc["latitude"] = lat if rng.random() < 0.8 else -lat   # most land and people are north
        sc["temp_mean"] = _un(next(u), *R["temp"])
        sc["temp_amp"] = _un(next(u), *R["temp_amp"])
        sc["pressure"] = _un(next(u), *R["pressure"])
        sc["rh_max"] = _un(next(u), *R["rh_max"])
        if "h_fixed" in R:
            sc["h_day"] = sc["h_night"] = _un(next(u), *R["h_fixed"])
            next(u)
        else:
            sc["h_day"] = _un(next(u), *R["h_day"])
            sc["h_night"] = min(_un(next(u), *R["h_night"]), sc["h_day"])
        sc["dilution"] = _lu(next(u), *R["dil"])
        sc["back_scale"] = _un(next(u), *BACK_SCALE)
        sc["init_scale"] = _lu(next(u), *INIT_SCALE)
        sc["diurnal_emis"] = R["diurnal_emis"]
        sc["gas_scale"] = {k: _lu(next(u), *v) if v[1] > 0 else 0.0
                           for k, v in R["gas"].items()}
        pm = _lu(next(u), *R["pm_flux"]) if R["pm_flux"][1] > 0 else 0.0
        if RECIPE["fire_pm_co"] and r == "biomass_burning":
            # fire gases follow the fire's particles: the VOC group (with CO) from a drawn PM/CO
            from .partmc_io import GAS_EMIT_TEMPLATE
            co = GAS_EMIT_TEMPLATE["CO"].mean() * 0.028             # kg m-2 s-1 at scale 1
            sc["gas_scale"]["voc"] = min(pm / _lu(rng.random(), *RECIPE["fire_pm_co"]) / co, 20.0)
        # optional sources: each is in the parcel with its probability, so that some parcels
        # (open ocean, sea ice, remote forest) have no combustion source at all
        # (a parcel may end up with no primary particle source, as clean forest air)
        names = [n for n in R["shares"] if rng.random() < R.get("optional", {}).get(n, 1.0)]
        # source shares: Dirichlet around the regime means, so that each parcel has its own mix
        if names:
            mean = np.array([R["shares"][n] for n in names])
            shares = rng.dirichlet((RECIPE["share_conc"] or 4.0 * len(names)) * mean / mean.sum())
            if "dominant" in R:
                dom = _un(rng.random(), *R["dominant"])
                k = rng.choice(len(names), p=mean / mean.sum())
                shares = shares * (1 - dom)
                shares[k] += dom
                sc["dominant_source"] = names[k]
        else:
            shares = []
        sc["sources"] = []
        for name, share in zip(names, shares):
            S = SOURCES[name]
            a0 = S["alpha0"] * _lu(rng.random(), *ALPHA0_FACTOR)
            modes = []
            for mshare, dg, ls in S["modes"]:
                modes.append(dict(mass_flux=pm * share * mshare,
                                  dg=_lu(rng.random(), *dg), log10_sigma=_un(rng.random(), *ls)))
            sc["sources"].append(dict(name=name, alpha0=a0, modes=modes))
        sc["nucleate_coeff"] = (_lu(rng.random(), *NUC_COEFF)
                                if rng.random() < NUC_PROB else 0.0)
        sc["nucleate_coeff"] *= RECIPE["nuc_factor"].get(r, 1.0)
        sc["seed"] = dict(kind=R["seed"], n_ait=_lu(next(u), *R["seed_n_ait"]),
                          dg_ait=_lu(next(u), *SEED_DG_AIT), n_acc=_lu(next(u), *R["seed_n_acc"]),
                          dg_acc=_lu(next(u), *SEED_DG_ACC))
        sc["seed"]["types"] = [i for i, ty in enumerate(SEEDS[R["seed"]])
                               if rng.random() < ty[4]]
        if RECIPE["seed_org"]:
            sc["seed"]["org"] = _un(rng.random(), *RECIPE["seed_org"])
        sc["so2_back"] = _lu(next(u), *R["so2_back"])
        sc["back_n100"] = R["back_n100"]
        sc["nucleate_diam"] = NUC_DIAM
        sc["nucleate_growth_rate"] = _lu(next(u), *NUC_GROWTH) * 1e-9 / 3600.0   # m s-1
        return sc
