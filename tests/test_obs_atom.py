"""Tests of the ATom-like quantities of a library state (scenlib.obs_atom)."""
import numpy as np

from scenlib.obs_atom import hoppel_dip, lib_quantities, two_mode_dip


def test_source_index_starts_at_zero():
    """A state in which the last source does not occur: the biomass-burning type must still be
    found by its name (the index into the source names starts at 0 and is not guessed)."""
    names = ["SO4", "OC", "BC", "H2O"]
    rho = np.array([1800.0, 1400.0, 1800.0, 1000.0])
    kap = np.array([0.65, 0.1, 0.0, 0.0])
    d = 300e-9
    m = rho[1] * np.pi / 6 * d ** 3
    mass = np.array([[0.0, m, 0.0, 0.0], [0.0, m, 0.0, 0.0]])
    n = np.array([1e6, 3e6])
    src = ["diesel", "biomass_burning", "shipping"]
    dmid = np.logspace(-8, -6, 41)
    one = np.ones(2, int)
    r, _ = lib_quantities(mass, n, rho, kap, names, 273.15, 101325.0, src, np.arange(2), one,
                          np.array([0, 1]), dmid)
    assert abs(r["f_bb"] - 0.75) < 1e-12 and r["f_comb"] == 0
    r, _ = lib_quantities(mass, n, rho, kap, names, 273.15, 101325.0, src, np.arange(2), one,
                          np.array([1, 1]), dmid)
    assert abs(r["f_bb"] - 1.0) < 1e-12


def test_two_mode_dip():
    dmid = np.logspace(np.log10(5e-9), np.log10(2e-6), 80)
    x = np.log10(dmid)
    mode = lambda mu, s: np.exp(-0.5 * ((x - np.log10(mu)) / s) ** 2)
    one = mode(150e-9, 0.2)
    two = mode(40e-9, 0.12) + mode(180e-9, 0.12)
    assert two_mode_dip(one, dmid) == 1.0             # one mode has no minimum between modes
    assert hoppel_dip(one, dmid) < 0.7                # but the shape descriptor is low for it
    assert two_mode_dip(two, dmid) < 0.3
    assert two_mode_dip(mode(40e-9, 0.2), dmid) == 1.0
    assert two_mode_dip(dmid ** -1.0, dmid) == 1.0    # monotonic
    edge = two + 0.05 * mode(16e-9, 0.02)             # a small bump at the edge is not a mode
    assert abs(two_mode_dip(edge, dmid) - two_mode_dip(two, dmid)) < 0.02
