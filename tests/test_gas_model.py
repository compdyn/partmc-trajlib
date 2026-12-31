"""Tests of the gas model "drawn" (partmc_io): background, partner share, losses."""
import math
import os
import tempfile

import numpy as np

from scenlib import partmc_io as io
from scenlib.regimes import REGIMES


def _parcel(regime, events=None, level=0.5):
    leg = dict(regime=regime, latitude=-40.0, h_day=800.0, h_night=400.0, so2_back=0.05,
               seg0=0, nseg=4, temp_mean=285.0, temp_amp=1.0)
    return dict(regime=regime, start_hour=6, n_seg=4, lifetime_h=24.0, legs=[leg],
                gas_level=level, dep_factor=1.0, events=events or {})


OPTS = dict(seg_h=6, t_output=10800)


def test_tables_cover_all_classes_and_known_species():
    assert set(io.GAS_BG) == set(REGIMES)
    for table in list(io.DEP_V.values()) + [io.GAS_CLEAN_VOC]:
        assert set(table) <= set(io.GAS_BACK_TEMPLATE)
    assert set(io.DEP_SURFACE) <= set(REGIMES)
    assert "free_troposphere" not in io.DEP_SURFACE


def test_background_follows_level_and_latitude():
    assert 50 < io.co_baseline(-60) < 60 and 115 < io.co_baseline(60) < 125
    sc = _parcel("marine")
    leg = sc["legs"][0]
    lo = io.gas_background(leg, dict(sc, gas_level=0.0))
    hi = io.gas_background(leg, dict(sc, gas_level=1.0))
    for s in ("CO", "O3", "HNO3", "PAN"):
        assert lo[s] < hi[s]
    assert lo["SO2"] == hi["SO2"] == 0.05           # the leg's own draw
    assert lo["ISOP"] == 0.0 and lo["DMS"] == 0.05
    north = io.gas_background(dict(leg, latitude=50.0), dict(sc, gas_level=0.0))
    assert north["CO"] > 1.8 * lo["CO"]
    assert all(v >= 0 and math.isfinite(v) for v in hi.values())


def test_mix_gas_takes_the_excess_over_the_partners_background():
    back = {"CO": 60.0, "O3": 20.0}
    partner = {"CO": 130.0, "O3": 40.0}
    partner_bg = {"CO": 110.0, "O3": 45.0}
    out = io.mix_gas(back, partner, 0.5, partner_bg)
    assert out == {"CO": 70.0, "O3": 17.5}
    assert io.mix_gas(back, partner, 0.0, partner_bg) == back
    assert io.mix_gas({"CO": 1.0}, {"CO": 0.0}, 1.0, {"CO": 50.0}) == {"CO": 0.0}   # not negative
    assert io.mix_gas(back, partner, 0.5) == {"CO": 95.0, "O3": 30.0}   # over the background


def test_losses():
    sc = _parcel("marine")
    full = io.gas_loss(sc, 0, OPTS, 21600.0)
    half = io.gas_loss(sc, 0, OPTS, 10800.0)
    assert full["HNO3"] > full["SO2"] > full["O3"] > 0 and "CO" not in full
    assert all(half[s] < full[s] for s in full)
    # ocean, 1 cm/s over 400 m (night) and 400-800 m (after 07:00 local)
    assert 0.01 * 21600 / 800 < full["HNO3"] < 0.01 * 21600 / 400
    assert io.gas_loss(_parcel("free_troposphere"), 0, OPTS, 21600.0) == {}
    rain = {"0": [dict(t0=3600, t1=7200, rate_gas=1e-4)]}
    wet = io.gas_loss(_parcel("free_troposphere", rain), 0, OPTS, 21600.0)
    assert wet == {"HCl": 1e-4 * 3600}
    assert io.gas_loss(_parcel("free_troposphere", rain), 0, OPTS, 5400.0)["HCl"] == 1e-4 * 1800
    assert io.gas_loss(_parcel("free_troposphere", rain), 1, OPTS, 21600.0) == {}
    # at night over land the deposition is slower
    day = io.gas_loss(dict(_parcel("forest"), start_hour=8), 0, OPTS, 3600.0)["O3"]
    night = io.gas_loss(dict(_parcel("forest"), start_hour=22), 0, OPTS, 3600.0)["O3"]
    assert night < day


def test_apply_gas_loss_changes_the_outputs_in_place():
    import netCDF4
    names = ["CO", "HNO3", "O3"]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "out"))
        for i in (1, 2, 3):
            with netCDF4.Dataset(os.path.join(d, "out", f"seg_0001_{i:08d}.nc"), "w") as f:
                f.createDimension("gas_species", 3)
                v = f.createVariable("gas_species", "i4", ("gas_species",))
                v.setncattr("names", ",".join(names))
                g = f.createVariable("gas_mixing_ratio", "f8", ("gas_species",))
                g[:] = [100.0, 1.0, 30.0]
        sc = _parcel("marine")
        loss = io.apply_gas_loss(d, sc, 0, OPTS)
        assert loss == io.gas_loss(sc, 0, OPTS, 21600.0)
        first = io.read_gas(os.path.join(d, "out", "seg_0001_00000001.nc"))
        mid = io.read_gas(os.path.join(d, "out", "seg_0001_00000002.nc"))
        last = io.read_gas(os.path.join(d, "out", "seg_0001_00000003.nc"))
        assert first == {"CO": 100.0, "HNO3": 1.0, "O3": 30.0}      # the state at the start
        assert last["CO"] == 100.0
        assert np.isclose(last["HNO3"], math.exp(-loss["HNO3"]))
        assert np.isclose(last["O3"], 30.0 * math.exp(-loss["O3"]))
        assert last["HNO3"] < mid["HNO3"] < 1.0
