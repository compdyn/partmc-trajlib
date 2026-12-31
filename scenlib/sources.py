"""Primary aerosol source classes.

Each class has a mean composition (mass fractions of MOSAIC species), a Dirichlet concentration
alpha0 that sets the particle-to-particle spread of composition at emission (small alpha0: wide
spread; alpha0 -> infinity: every particle has the mean composition), and one or more lognormal
size modes, each with a share of the class's emitted mass and ranges for the number geometric mean
diameter and log10 of the geometric standard deviation.

Values follow the urban-plume emissions of Riemer et al. (2009) where they exist, and otherwise
measurements (Willis et al. 2016 for the BC-rich fraction of traffic particles, Pham et al. 2017
for sea spray, Panta et al. 2023 for dust); see the paper.
"""
import math

# name: dict(comp={species: mass fraction}, alpha0=..., modes=[(mass share, (dg_lo, dg_hi) m,
#            (log10 sigma lo, hi))])
SOURCES = {
    "diesel": dict(comp={"BC": 0.55, "OC": 0.43, "SO4": 0.02}, alpha0=4.0,
                   modes=[(1.0, (3e-8, 7e-8), (0.20, 0.27))]),
    "gasoline": dict(comp={"OC": 0.78, "BC": 0.20, "SO4": 0.02}, alpha0=4.0,
                     modes=[(1.0, (2e-8, 5e-8), (0.20, 0.27))]),
    "cooking": dict(comp={"OC": 0.97, "Cl": 0.01, "NO3": 0.02}, alpha0=10.0,
                    modes=[(1.0, (6e-8, 1.2e-7), (0.22, 0.30))]),
    "residential": dict(comp={"OC": 0.60, "BC": 0.25, "SO4": 0.08, "OIN": 0.05, "Cl": 0.02},
                        alpha0=3.0, modes=[(1.0, (6e-8, 1.5e-7), (0.20, 0.28))]),
    "biomass_burning": dict(comp={"OC": 0.86, "BC": 0.07, "SO4": 0.02, "NO3": 0.01, "Cl": 0.02,
                                  "NH4": 0.01, "OIN": 0.01}, alpha0=8.0,
                            modes=[(1.0, (8e-8, 1.6e-7), (0.18, 0.25))]),
    "industry": dict(comp={"SO4": 0.35, "OIN": 0.35, "OC": 0.15, "BC": 0.10, "NH4": 0.05},
                     alpha0=3.0, modes=[(0.6, (4e-8, 1e-7), (0.20, 0.30)),
                                        (0.4, (1e-6, 3e-6), (0.20, 0.30))]),
    "shipping": dict(comp={"SO4": 0.45, "OC": 0.35, "BC": 0.12, "OIN": 0.05, "NH4": 0.03},
                     alpha0=4.0, modes=[(1.0, (3e-8, 7e-8), (0.20, 0.27))]),
    "road_dust": dict(comp={"OIN": 0.90, "CO3": 0.04, "Ca": 0.03, "OC": 0.03}, alpha0=20.0,
                      modes=[(1.0, (1e-6, 3e-6), (0.15, 0.25))]),
    "desert_dust": dict(comp={"OIN": 0.93, "CO3": 0.04, "Ca": 0.03}, alpha0=30.0,
                        modes=[(0.1, (2e-7, 5e-7), (0.20, 0.30)),
                               (0.9, (1e-6, 3e-6), (0.20, 0.30))]),
    # sea spray: film drops enriched in organics, jet drops nearly pure sea salt
    "sea_spray_film": dict(comp={"Cl": 0.38, "Na": 0.21, "SO4": 0.05, "OC": 0.36}, alpha0=5.0,
                           modes=[(1.0, (6e-8, 1.2e-7), (0.20, 0.30))]),
    "sea_spray_jet": dict(comp={"Cl": 0.54, "Na": 0.30, "SO4": 0.076, "Ca": 0.012,
                                "OC": 0.072}, alpha0=30.0,
                          modes=[(1.0, (5e-7, 1.5e-6), (0.20, 0.30))]),
}

# Aged background populations, used for the seeds of the first generation. Each is a mixture of
# particle types (number share, mean composition, alpha0, modes, probability): a Dirichlet gives
# every particle some of every species with a positive mean, so species found only in some
# particles (BC, dust, sea salt) get their own types. modes "both": the type is in the Aitken
# and accumulation modes, with its share of each; "acc": only in the accumulation mode (dust and
# sea salt are rare below 100 nm). A type is in a parcel's seed with the given probability, so
# some seeds have no dust, BC or sea salt at all; the shares of the types present are
# renormalized in each mode.
_SULF_ORG = {"SO4": 0.35, "NH4": 0.13, "NO3": 0.07, "OC": 0.20, "API1": 0.15, "LIM1": 0.05,
             "ARO1": 0.05}
_BC_AGED = {"BC": 0.25, "OC": 0.30, "SO4": 0.25, "NH4": 0.09, "NO3": 0.06, "API1": 0.05}
_DUST_AGED = {"OIN": 0.80, "CO3": 0.04, "Ca": 0.03, "SO4": 0.06, "NO3": 0.04, "OC": 0.03}
_SALT_AGED = {"Na": 0.28, "Cl": 0.35, "SO4": 0.15, "NO3": 0.07, "OC": 0.10, "MSA": 0.05}
_MARINE_SULF = {"SO4": 0.50, "NH4": 0.10, "MSA": 0.10, "OC": 0.25, "API1": 0.05}
# Seed particles are never removed by dilution (the background air is itself a pool state that
# descends from seeds), so a seed type persists in every descendant until coagulation or wet
# removal takes it. BC shares are therefore set from remote observations of the BC-containing
# number fraction of accumulation-mode particles: about 1e-3 to 1e-2 in remote marine and free
# tropospheric air, a few 1e-2 in Arctic haze, and 0.05 to 0.15 in continental boundary layers.
SEEDS = {
    "continental": [(0.87, _SULF_ORG, 30.0, "both", 1.0), (0.10, _BC_AGED, 10.0, "both", 1.0),
                    (0.03, _DUST_AGED, 20.0, "acc", 0.5)],
    "remote": [(0.97, _SULF_ORG, 30.0, "both", 1.0), (0.02, _BC_AGED, 10.0, "both", 0.4),
               (0.01, _DUST_AGED, 20.0, "acc", 0.4)],
    "marine": [(0.88, _MARINE_SULF, 30.0, "both", 1.0), (0.11, _SALT_AGED, 20.0, "acc", 1.0),
               (0.01, _BC_AGED, 10.0, "both", 0.3)],
    "dust": [(0.60, _SULF_ORG, 20.0, "both", 1.0), (0.30, _DUST_AGED, 20.0, "acc", 1.0),
             (0.10, _BC_AGED, 10.0, "both", 1.0)],
    "arctic": [(0.90, _MARINE_SULF, 30.0, "both", 1.0), (0.03, _BC_AGED, 10.0, "both", 0.4),
               (0.07, _SALT_AGED, 20.0, "acc", 0.7)],
}

DENSITY = {"SO4": 1800, "NO3": 1800, "Cl": 2200, "NH4": 1800, "MSA": 1800, "ARO1": 1400,
           "ARO2": 1400, "ALK1": 1400, "OLE1": 1400, "API1": 1400, "API2": 1400,
           "LIM1": 1400, "LIM2": 1400, "CO3": 2600, "Na": 2200, "Ca": 2600, "OIN": 2600,
           "OC": 1000, "BC": 1800, "H2O": 1000}


def mean_density(comp):
    """Density (kg m-3) of a particle with the given mass fractions."""
    tot = sum(comp.values())
    return tot / sum(f / DENSITY[s] for s, f in comp.items())


def number_per_mass(dg, log10_sigma, rho):
    """Particles per kg for a lognormal mode with number geometric mean diameter dg (m)."""
    ln_sigma = log10_sigma * math.log(10.0)
    mean_vol = math.pi / 6 * dg ** 3 * math.exp(4.5 * ln_sigma ** 2)
    return 1.0 / (rho * mean_vol)
