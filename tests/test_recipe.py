"""Tests of the recipes (recipe.py) and of the mechanisms they switch on."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from scenlib import history, partmc_io as io, recipe


def _in_subprocess(code):
    """Recipes change module constants, so each is tried in its own interpreter."""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_plain_changes_nothing():
    out = _in_subprocess(
        "import copy\n"
        "from scenlib import recipe, regimes, sources, partmc_io as io\n"
        "a = copy.deepcopy((regimes.REGIMES, regimes.CLOUD_PER_DAY, sources.SEEDS, io.CO_SOUTH))\n"
        "P = recipe.use('plain')\n"
        "assert a == (regimes.REGIMES, regimes.CLOUD_PER_DAY, sources.SEEDS, io.CO_SOUTH)\n"
        "assert P['gas_model'] == 'partner' and not P['aloft_back'] and not P['cross']\n"
        "leg = dict(seed=dict(kind='remote', n_ait=1e8, n_acc=5e7, dg_ait=3e-8, dg_acc=1e-7))\n"
        "assert io.aloft_seed(leg) == leg['seed']\n"
        "print('ok')")
    assert out.strip() == "ok"


def test_library_applies_and_a_file_overrides():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.json")
        json.dump({"aloft_ait": 7.0, "set": {"regimes.CLOUD_PER_DAY.marine": 0.123,
                                             "partmc_io.CO_SOUTH": 41.0}}, open(path, "w"))
        out = _in_subprocess(
            "from scenlib import recipe, regimes, sources, partmc_io as io\n"
            f"P = recipe.use('library', {path!r})\n"
            "assert P['gas_model'] == 'drawn' and P['aloft_ait'] == 7.0\n"
            "assert regimes.CLOUD_PER_DAY['marine'] == 0.123 and io.CO_SOUTH == 41.0\n"
            "assert abs(io.co_baseline(-80) - 41.0) < 0.1\n"
            "print('ok')")
    assert out.strip() == "ok"


def test_smoke_type_carries_a_biomass_source_name():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.json")
        json.dump({"smoke": {"share": 0.3, "prob": 1.0, "bc": 0.02}}, open(path, "w"))
        out = _in_subprocess(
            "import os, tempfile\n"
            "from scenlib import recipe, sources, partmc_io as io\n"
            f"recipe.use('plain', {path!r}); recipe.use('plain', {path!r})\n"
            "types = sources.SEEDS['remote']\n"
            "assert sum(len(t) > 5 for t in types) == 1 and abs(sum(types[-1][1].values()) - 1) < 1e-9\n"
            "d = tempfile.mkdtemp()\n"
            "seed = dict(kind='remote', n_ait=1e8, n_acc=5e7, dg_ait=3e-8, dg_acc=1e-7)\n"
            "io.write_seed_dist(os.path.join(d, 'x.dat'), seed)\n"
            "t = open(os.path.join(d, 'x.dat')).read()\n"
            "assert 'mode_name seed_accum_biomass_burning_aged' in t\n"
            "assert 'seed_aitken_biomass' not in t\n"
            "print('ok')")
    assert out.strip() == "ok"


def test_aloft_seed_shape():
    old = dict(recipe.P)
    try:
        recipe.P.update(aloft_ait=3.0, aloft_acc=0.4, aloft_dg=[3e-8, 6e-8], aloft_ls=0.28)
        leg = dict(seed=dict(kind="remote", n_ait=1e8, n_acc=5e7, dg_ait=2e-8, dg_acc=1e-7))
        s = io.aloft_seed(leg)
        assert s["n_ait"] == 3e8 and s["n_acc"] == 2e7 and s["ls_ait"] == 0.28
        assert np.isclose(s["dg_ait"], 3e-8)
        assert np.isclose(io.aloft_seed(dict(seed=dict(leg["seed"], dg_ait=5e-8)))["dg_ait"], 6e-8)
        assert leg["seed"]["n_ait"] == 1e8          # the leg's own seed is not changed
    finally:
        recipe.P.clear()
        recipe.P.update(old)


def test_rain_on_entering_the_free_troposphere():
    old = dict(recipe.P)
    legs = [dict(regime="marine", seg0=0, n_seg=3), dict(regime="free_troposphere", seg0=3, n_seg=4),
            dict(regime="forest", seg0=7, n_seg=2), dict(regime="free_troposphere", seg0=9, n_seg=2)]
    try:
        rng = np.random.default_rng(1)
        ev = history.synthetic_events(rng, legs, 6, wet=[0] * 11)
        assert not any(e.get("loft") for es in ev.values() for e in es)
        recipe.P.update(loft=dict(prob=0.7, e_act=(0.7, 0.98)))
        n = 0
        for _ in range(300):
            ev = history.synthetic_events(rng, legs, 6, wet=[0] * 11)
            for s, es in ev.items():
                assert all(a["t1"] <= b["t0"] for a, b in zip(es, es[1:]))
                for e in es:
                    if e.get("loft"):
                        assert s in (3, 9) and e["t0"] == 0 and e["rate_act"] > 0
                        n += 1
        assert 0.6 < n / 600 < 0.8
    finally:
        recipe.P.clear()
        recipe.P.update(old)


def test_nucleation_factor_by_class():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.json")
        json.dump({"nuc_factor": {"marine": 0.01}}, open(path, "w"))
        code = ("from scenlib import recipe, regimes\n"
                "import sys\n"
                "recipe.use('plain', sys.argv[1] if len(sys.argv) > 1 else None)\n"
                "s = regimes.ScenarioSampler(3)\n"
                "print([s.sample(6.0, c)['nucleate_coeff'] for c in ('marine', 'urban') for _ in range(9)])")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        a, b = [np.array(json.loads(subprocess.run(
            [sys.executable, "-c", code] + x, capture_output=True, text=True, cwd=root,
            check=True).stdout)) for x in ([], [path])]
    assert (a[:9] > 0).any() and np.allclose(b[:9], 0.01 * a[:9]) and np.allclose(b[9:], a[9:])


def test_environment_from_the_trajectory():
    from scenlib import regimes
    from scenlib.traj_bank import Bank

    class Fake(Bank):                       # one trajectory: 2 days of sea below 5 days aloft
        def __init__(self):
            n = 81
            self.out_h, self.env = 3, dict(
                temp=np.full((1, n), 285.0), rh=np.full((1, n), 0.6),
                p_hpa=np.full((1, n), 990.0), blh=np.full((1, n), 700.0))
            self.env["temp"][0, 17:], self.env["p_hpa"][0, 17:] = 225.0, 600.0
            self.env["blh"][0, :17:2] = 400.0

        def draw(self, regime, season=None, rng=None, hours=240, step_h=6, index=None,
                 min_episode_h=0):
            n = int(hours // step_h)
            c = ["free_troposphere"] * max(n - 8, 0) + ["marine"] * min(n, 8)
            return dict(index=0, classes=c, wet=[False] * n, arr_lat=-40.0, arr_lon=90.0,
                        arr_month=1, arr_doy=3, arr_hour=6, arr_zagl=100.0)

    old = dict(recipe.P)
    try:
        for env in ("ranges", "traj"):
            recipe.P.update(env=env)
            s = regimes.ScenarioSampler(5)
            for _ in range(20):
                sc = s.sample_parcel(6.0, "marine", bank=Fake())
                last = sc["legs"][-1]
                assert last["regime"] == "marine"
                if env == "ranges":
                    continue
                assert last["temp_mean"] == 285.0 or len(sc["legs"]) > 1
                assert 400.0 == last["h_night"] < last["h_day"] == 700.0
                assert np.isclose(io.rh_at(dict(sc), sc["lifetime_h"] * 3600 - 1), 0.6, atol=0.15)
                # arrival at 12 h local time on 3 January
                assert (sc["start_hour"] + sc["lifetime_h"]) % 24 == 12
                days = (sc["start_hour"] + sc["lifetime_h"]) // 24
                assert (sc["start_day"] - 1 + days) % 365 == 2
                for leg in sc["legs"][:-1]:
                    assert leg["temp_mean"] >= regimes.ENV_TEMP[0] and leg["h_day"] == 1000
    finally:
        recipe.P.clear()
        recipe.P.update(old)


def test_organic_fraction_of_a_seed():
    from scenlib.sources import SEEDS
    for kind in SEEDS:
        for org in (0.0, 0.05, 0.6):
            c = io.with_organic_fraction(SEEDS[kind][0][1], org)
            assert np.isclose(sum(c.values()), 1.0)
            assert np.isclose(sum(c.get(s, 0) for s in ("OC", "API1", "LIM1", "ARO1")), org)


def test_separate_gas_levels():
    leg = dict(regime="marine", latitude=-40.0, so2_back=0.02)
    lo = dict(co=0.0, o3=0.0, nox=0.0, nh3=0.0)
    a = io.gas_background(leg, dict(gas_levels=lo))
    b = io.gas_background(leg, dict(gas_levels=dict(lo, nox=1.0)))
    assert b["NO2"] > 10 * a["NO2"] and b["CO"] == a["CO"] and b["O3"] == a["O3"]
    assert b["NH3"] == a["NH3"] and a["SO2"] == 0.02
    assert set(io.GAS_REACTIVE_RANGE) == set(io.GAS_BG)
    for r in io.GAS_BG:
        x = io.gas_background(dict(leg, regime=r), dict(gas_levels=lo))
        assert all(v >= 0 for v in x.values())


def test_fire_gases_follow_the_particles():
    from scenlib import regimes
    old = dict(recipe.P)
    co = io.GAS_EMIT_TEMPLATE["CO"].mean() * 0.028
    try:
        recipe.P.update(fire_pm_co=[0.05, 0.3], share_conc=4.0)
        s = regimes.ScenarioSampler(2)
        for _ in range(50):
            sc = s.sample(6.0, "biomass_burning")
            pm = sum(m["mass_flux"] for x in sc["sources"] for m in x["modes"])
            v = sc["gas_scale"]["voc"]
            assert v == 20.0 or 0.05 <= pm / (v * co) <= 0.3 + 1e-9
    finally:
        recipe.P.clear()
        recipe.P.update(old)


def test_interpolation_along_trajectories():
    from scenlib.traj_env import interpolate, relative_humidity
    time, lev = np.arange(5) * 6 + 600, np.array([700.0, 850.0, 1000.0])
    t, l, x, y = np.meshgrid(time, lev, np.arange(360.0), np.arange(-90.0, 91.0), indexing="ij")
    a = 0.1 * t + 0.02 * l + 0.3 * y + np.cos(np.radians(x))
    h, p, la, lo = [np.array([[v]]) for v in (607.5, 900.0, -33.3, 359.5)]
    want = 60.75 + 18.0 - 9.99 + np.cos(np.radians(0.5))
    assert np.isclose(interpolate(a, h, p, la, lo, time, lev), want, atol=1e-3)
    assert 0.95 < relative_humidity(288.15, 0.0106, 1000.0) < 1.05


def test_restore_from_recorded_settings():
    out = _in_subprocess(
        "import json\n"
        "from scenlib import recipe, partmc_io as io\n"
        "recipe.restore(json.loads(json.dumps({'set': {'partmc_io.DEP_NIGHT_LAND': 0.7}})))\n"
        "assert io.DEP_NIGHT_LAND == 0.7 and recipe.P['gas_model'] == 'partner'\n"
        "recipe.restore(None)\n"
        "print('ok')")
    assert out.strip() == "ok"


def test_library_recipe_is_complete():
    """Every setting of the library exists, its overrides point to existing constants, and an ensemble's
    JSON record restores the same settings."""
    import importlib
    import json
    assert not set(recipe.LIBRARY) - set(recipe.PLAIN)
    for key in recipe.LIBRARY["set"]:
        mod, name, *keys = key.split(".")
        target = getattr(importlib.import_module("scenlib." + mod), name)
        for k in keys[:-1]:
            target = target[k]
        assert not keys or keys[-1] in target or keys[-1] == "isop", key
    again = json.loads(json.dumps(recipe.LIBRARY))
    assert again == json.loads(json.dumps({**recipe.PLAIN, **again}))
