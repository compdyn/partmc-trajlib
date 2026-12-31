"""Writing PartMC inputs for parcel segments, and reading PartMC outputs.

A parcel lives in its own directory. The files that hold for its whole life (temperature,
pressure and height profiles, gas and aerosol emissions) are written once, at birth, with times
counted from the birth. Each segment has a subdirectory with its spec file, background files and,
for the first segment, the initial state. Later segments restart from the last output of the
previous segment, so elapsed time, and with it the profiles, continue across segments.
"""
import math
import os
import shutil
import threading

import numpy as np

from .sources import SEEDS, SOURCES, mean_density, number_per_mass

DATA = os.path.join(os.path.dirname(__file__), "data")
# the HDF5 library under netCDF4 is not thread-safe
NC_LOCK = threading.Lock()

NOX = ["NO", "NO2"]
SO2 = ["SO2"]
NH3 = ["NH3"]
VOC = ["CO", "ALD2", "HCHO", "ETH", "OLEI", "OLET", "TOL", "XYL", "AONE", "PAR", "ISOP",
       "CH3OH", "ANOL"]
# biogenic template fluxes at scale 1 (mol m-2 s-1): isoprene peak at noon, terpenes constant
BIO_ISOP_PEAK = 4e-9
BIO_API = 5e-10
BIO_LIM = 2e-10
DMS_FLUX = 1e-10


def _read_table(path):
    """Read a PartMC time table (rows: name values...) into a dict of lists of strings."""
    rows = {}
    order = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if not line:
            continue
        w = line.split()
        if w[0] in rows:   # duplicated row name (commented variants are already dropped)
            continue
        rows[w[0]] = w[1:]
        order.append(w[0])
    return rows, order


def _gas_templates():
    """Anthropogenic gas flux diurnal templates (mol m-2 s-1, 24 hourly values) of the urban
    plume, including its emission rate factor of 0.5, and the default background (ppb)."""
    rows, _ = _read_table(os.path.join(DATA, "gas_emit.dat"))
    rate = float(rows["rate"][0])
    emit = {}
    for s in NOX + SO2 + NH3 + VOC:
        v = [float(x.replace("d", "e")) for x in rows[s][:24]]
        emit[s] = rate * np.array(v)
    rows, order = _read_table(os.path.join(DATA, "gas_back.dat"))
    back = {s: float(rows[s][0].replace("d", "e")) for s in order if s not in ("time", "rate")}
    return emit, back


GAS_EMIT_TEMPLATE, GAS_BACK_TEMPLATE = _gas_templates()


def sat_vapor_pressure(temp):
    """Water saturation vapor pressure (Pa), as PartMC computes it."""
    return 611.2 * 10.0 ** (7.45 * (temp - 273.15) / (temp - 38.0))


def legs(sc):
    """The legs of a parcel (a parcel without legs is one leg)."""
    if "legs" in sc:
        return sc["legs"]
    leg = dict(sc, seg0=0, nseg=sc["n_seg"], leg_h=sc["lifetime_h"])
    return [leg]


def leg_for_seg(sc, seg):
    for leg in legs(sc):
        if leg["seg0"] <= seg < leg["seg0"] + leg["nseg"]:
            return leg
    return legs(sc)[-1]


def seg_h(sc):
    return sc["lifetime_h"] / sc["n_seg"]


def leg_at(sc, t):
    """The leg a parcel is in at time t (s from birth), and the leg's start time (s)."""
    s = int(t // (seg_h(sc) * 3600.0))
    leg = leg_for_seg(sc, min(s, sc["n_seg"] - 1))
    return leg, leg["seg0"] * seg_h(sc) * 3600.0


def local_hour(sc, t):
    return (sc["start_hour"] + t / 3600.0) % 24.0


def temperature(sc, t):
    h = local_hour(sc, t)
    leg, _ = leg_at(sc, t)
    return leg["temp_mean"] + leg["temp_amp"] * math.sin(2 * math.pi * (h - 9.0) / 24.0)


def height(sc, t):
    h = local_hour(sc, t)
    leg, _ = leg_at(sc, t)
    hd, hn = leg["h_day"], leg["h_night"]
    if 7.0 <= h < 13.0:
        return hn + (hd - hn) * (h - 7.0) / 6.0
    if 13.0 <= h < 18.0:
        return hd
    if 18.0 <= h < 19.0:
        return hd + (hn - hd) * (h - 18.0)
    return hn


def rh_at(sc, t):
    """Relative humidity at time t (s). Water vapor is conserved within a leg, so RH follows
    temperature, scaled so that its maximum over the leg is the leg's rh_max."""
    leg, t0 = leg_at(sc, t)
    times = t0 + np.arange(0.0, leg["leg_h"] * 3600.0 - 1.0, 600.0)
    es = np.array([sat_vapor_pressure(temperature(sc, x)) for x in times])
    pv = leg["rh_max"] * es.min()
    return pv / sat_vapor_pressure(temperature(sc, t))


def _hours(sc):
    """Profile times and the times at which their values are taken: hourly, plus a point 1 s
    after each leg start. The point at a leg start keeps the old leg's value, so a segment ends
    in its own leg's conditions and the step to the new leg happens just after the restart
    (where restart_rh() sets the humidity) instead of ramping through the old leg's last hour."""
    starts = {leg["seg0"] * seg_h(sc) * 3600.0 for leg in legs(sc)[1:]}
    times = sorted(set(np.arange(0, int(sc["lifetime_h"]) + 2) * 3600.0)
                   | {t + 1.0 for t in starts})
    return np.array(times), np.array([t - 1.0 if t in starts else t for t in times])


def _write_profile(path, name, unit, times, values):
    with open(path, "w") as f:
        f.write(f"# time (s)\n# {name} ({unit})\n")
        f.write("time " + " ".join(f"{t:.0f}" for t in times) + "\n")
        f.write(f"{name} " + " ".join(f"{v:.6g}" for v in values) + "\n")


def _emis_factor(sc, t):
    """Diurnal and on/off factor of the emissions at time t (s): emissions are on for the
    first emis_h hours of each leg."""
    leg, t0 = leg_at(sc, t)
    if t - t0 >= leg["emis_h"] * 3600.0:
        return 0.0
    if leg["diurnal_emis"] == "traffic":
        shape = GAS_EMIT_TEMPLATE["NO"]
        return shape[int(local_hour(sc, t)) % 24] / shape.mean()
    return 1.0


def write_comp(path, comp, alpha0=None):
    with open(path, "w") as f:
        f.write("# mass fractions\n")
        if alpha0 is not None:
            f.write(f"dirichlet_concentration {alpha0:.6g}\n")
        for s, v in comp.items():
            f.write(f"{s} {v:.6g}\n")


def write_parcel_files(pdir, sc):
    """Write the files that hold for the whole life of a parcel."""
    os.makedirs(pdir, exist_ok=True)
    for f in ("aero_data.dat", "gas_data.dat"):
        shutil.copy(os.path.join(DATA, f), os.path.join(pdir, f))
    times, evt = _hours(sc)
    _write_profile(os.path.join(pdir, "temp.dat"), "temp", "K", times,
                   [temperature(sc, t) for t in evt])
    _write_profile(os.path.join(pdir, "pres.dat"), "pressure", "Pa", times,
                   [leg_at(sc, t)[0]["pressure"] for t in evt])
    _write_profile(os.path.join(pdir, "height.dat"), "height", "m", times,
                   [height(sc, t) for t in evt])
    # gas emissions
    rows = {}
    for t in evt:
        leg, t0 = leg_at(sc, t)
        gs = leg["gas_scale"]
        on = 1.0 if t - t0 < leg["emis_h"] * 3600.0 else 0.0
        hr = int(local_hour(sc, t)) % 24
        flat = leg["diurnal_emis"] == "flat"
        for group, species in (("nox", NOX), ("so2", SO2), ("nh3", NH3), ("voc", VOC)):
            for s in species:
                tmpl = GAS_EMIT_TEMPLATE[s]
                v = tmpl.mean() if flat else tmpl[hr]
                rows.setdefault(s, []).append(on * gs[group] * v)
        sun = max(0.0, math.sin(math.pi * (local_hour(sc, t) - 6.0) / 12.0))
        rows.setdefault("ISOP_bio", []).append(on * gs.get("isop", gs["bio"]) * BIO_ISOP_PEAK
                                               * sun)
        rows.setdefault("API", []).append(on * gs["bio"] * BIO_API)
        rows.setdefault("LIM", []).append(on * gs["bio"] * BIO_LIM)
        rows.setdefault("DMS", []).append(on * gs["dms"] * DMS_FLUX)
    rows["ISOP"] = list(np.array(rows["ISOP"]) + np.array(rows.pop("ISOP_bio")))
    with open(os.path.join(pdir, "gas_emit.dat"), "w") as f:
        f.write("# time (s)\n# rate = scaling parameter\n# emissions (mol m^{-2} s^{-1})\n")
        f.write("time " + " ".join(f"{t:.0f}" for t in times) + "\n")
        f.write("rate " + " ".join("1" for _ in times) + "\n")
        for s, v in rows.items():
            f.write(f"{s} " + " ".join(f"{x:.4e}" for x in v) + "\n")
    # aerosol emissions: per leg, one distribution with a mode per source class and size mode
    multi = "legs" in sc
    for i_leg, leg in enumerate(legs(sc)):
        tag = f"L{i_leg}_" if multi else ""
        with open(os.path.join(pdir, f"aero_emit_dist{'_' + tag[:-1] if multi else ''}.dat"),
                  "w") as f:
            for src in leg["sources"]:
                S = SOURCES[src["name"]]
                comp_file = f"aero_emit_comp_{tag}{src['name']}.dat"
                write_comp(os.path.join(pdir, comp_file), S["comp"], src["alpha0"])
                rho = mean_density(S["comp"])
                for m in src["modes"]:
                    n = m["mass_flux"] * number_per_mass(m["dg"], m["log10_sigma"], rho)
                    if n <= 0:
                        continue
                    f.write(f"mode_name {src['name']}\nmass_frac ../{comp_file}\n"
                            f"diam_type geometric\nmode_type log_normal\nnum_conc {n:.4e}\n"
                            f"geom_mean_diam {m['dg']:.4e}\nlog10_geom_std_dev "
                            f"{m['log10_sigma']:.4f}\n\n")
    def dist_at(t):
        if not multi:
            return "../aero_emit_dist.dat"
        leg, _ = leg_at(sc, t)
        return f"../aero_emit_dist_L{sc['legs'].index(leg)}.dat"
    with open(os.path.join(pdir, "aero_emit.dat"), "w") as f:
        f.write("# time (s)\n# rate (s^{-1})\n# aerosol distribution filename\n")
        f.write("time " + " ".join(f"{t:.0f}" for t in times) + "\n")
        f.write("rate " + " ".join(f"{_emis_factor(sc, t):.4g}" for t in evt) + "\n")
        f.write("dist " + " ".join(dist_at(t) for t in evt) + "\n")


def first_emitting_seg(pdir, seg_h):
    """First segment of a parcel in which particles are emitted, from the files that PartMC
    reads, or None. An hour counts if the emission at its start or its end is not zero."""
    def emits(f):
        return any(line.startswith("num_conc") and float(line.split()[1]) > 0
                   for line in open(os.path.normpath(os.path.join(pdir, "s00", f))))
    rows = {}
    for line in open(os.path.join(pdir, "aero_emit.dat")):
        t = line.split()
        if t and not t[0].startswith("#"):
            rows[t[0]] = t[1:]
    has = {f: emits(f) for f in set(rows["dist"])}
    on = [float(r) > 0 and has[f] for r, f in zip(rows["rate"], rows["dist"])]
    times = [float(t) for t in rows["time"]]
    for i in range(len(on)):
        if on[i] or (i + 1 < len(on) and on[i + 1]):
            return int(times[i] // (seg_h * 3600.0))
    return None


def with_organic_fraction(comp, org):
    """The composition with its organic species scaled to a mass fraction org in total, and
    the others to the rest."""
    species = ("OC", "ARO1", "ARO2", "ALK1", "OLE1", "API1", "API2", "LIM1", "LIM2")
    have = sum(v for s, v in comp.items() if s in species)
    rest = sum(comp.values()) - have
    return {s: v * (org / have if s in species else (1.0 - org) / rest)
            for s, v in comp.items()}


def write_seed_dist(path, seed, scale=1.0):
    """Lognormal seed population (aged background) for the first generation."""
    types = SEEDS[seed["kind"]]
    present = seed.get("types", range(len(types)))
    with open(path, "w") as f:
        for name, n, dg, ls, mode in (
                ("seed_aitken", seed["n_ait"], seed["dg_ait"], seed.get("ls_ait", 0.2), "ait"),
                ("seed_accum", seed["n_acc"], seed["dg_acc"], seed.get("ls_acc", 0.22), "acc")):
            use = [i for i in present if types[i][3] == "both" or types[i][3] == mode]
            tot = sum(types[i][0] for i in use)
            for i_type in use:
                share, comp, alpha0 = types[i_type][:3]
                if i_type == 0 and "org" in seed:
                    comp = with_organic_fraction(comp, seed["org"])
                comp_file = f"seed_comp_{seed['kind']}_{i_type}.dat"
                write_comp(os.path.join(os.path.dirname(path), comp_file), comp, alpha0)
                # a type may name its source (sixth entry), which the mode name carries
                tag = types[i_type][5] if len(types[i_type]) > 5 else i_type
                f.write(f"mode_name {name}_{tag}\nmass_frac {comp_file}\n"
                        "diam_type geometric\nmode_type log_normal\n"
                        f"num_conc {n * share / tot * scale:.4e}\n"
                        f"geom_mean_diam {dg:.4e}\nlog10_geom_std_dev {ls:.3f}\n\n")


def aloft_seed(leg):
    """Seed population of air from aloft (recipe settings aloft_*): the leg's seed with more
    Aitken and fewer accumulation-mode particles and one broad Aitken mode, as the air of the
    middle troposphere that has come down from the upper troposphere."""
    from .recipe import P
    seed = dict(leg["seed"])
    seed["n_ait"] *= P["aloft_ait"]
    seed["n_acc"] *= P["aloft_acc"]
    if P["aloft_dg"]:       # the seed's place in its diameter range, in the range for aloft
        lo, hi = P["aloft_dg"]
        u = math.log(seed["dg_ait"] / 2e-8) / math.log(2.5)
        seed["dg_ait"] = lo * (hi / lo) ** min(max(u, 0.0), 1.0)
    if P["aloft_ls"]:
        seed["ls_ait"] = P["aloft_ls"]
    return seed


def write_population_dist(path, pop_file, scale):
    with open(path, "w") as f:
        f.write("mode_name pool\nmass_frac ../pop_comp_unused.dat\ndiam_type geometric\n"
                f"mode_type population\npopulation_file {pop_file}\n"
                f"num_conc_scale {scale:.6g}\n")
    unused = os.path.join(os.path.dirname(os.path.dirname(path)), "pop_comp_unused.dat")
    if not os.path.exists(unused):
        write_comp(unused, {"SO4": 1.0})


def write_gas_state_file(path, mix, rate=None):
    """Gas init (rate None) or background file with the given mixing ratios (ppb)."""
    with open(path, "w") as f:
        if rate is None:
            f.write("# species  mixing ratio (ppb)\n")
        else:
            f.write(f"# time (s)\n# rate (s^-1)\n# concentrations (ppb)\ntime 0\n"
                    f"rate {rate:.4e}\n")
        for s, v in mix.items():
            f.write(f"{s} {max(v, 0.0):.6e}\n")


def regime_gas_background(sc):
    """Background gas mixing ratios (ppb) for a parcel without a partner yet."""
    mix = dict(GAS_BACK_TEMPLATE)
    clean = sc["regime"] in ("marine", "polar", "free_troposphere", "coastal_shipping")
    if clean:
        for s in ("NO", "NO2", "HNO3", "SO2", "NH3", "HCl", "PAN", "ONIT"):
            mix[s] *= 0.1
        mix["O3"] = 30.0
        mix["CO"] = 80.0
    if sc["regime"] in ("marine", "coastal_shipping", "polar"):
        mix["DMS"] = 0.05
    if "so2_back" in sc:
        mix["SO2"] = sc["so2_back"]
    return mix


# --- gas model "drawn" (ensemble.py --gas-model drawn) -------------------------------------
# With the gases of the partner state as background, the long-lived gases
# accumulate from one generation of parcels to the next: nothing removes them. Here:
# 1. Each parcel draws a gas level u in (0, 1). The background of a leg is the class
#    background at that level: CO is a factor on a latitude baseline, ozone a range in ppb
#    (both log-uniform in u), and the reactive gases scale with 10**(u - 0.5).
# 2. The background and the initial gases of a parcel are this drawn background plus a share
#    of the excess of the partner's gases over the partner's own drawn background (mix_gas),
#    so that a partner passes on its pollution but not its latitude or class.
# 3. Dry deposition, and washout of HCl in rain, are applied by the driver to the outputs of
#    each segment (apply_gas_loss), in the boundary-layer classes only. (PartMC has no dry
#    deposition of gases, and its rain removes HNO3, H2SO4, NH3, H2O2 and SO2.)
GAS_SHARE = 0.5      # share of the partner's gas excess in the background, times the scale
# class: (CO factor on the latitude baseline), (ozone, ppb), both from u = 0 to u = 1
GAS_BG = {
    "marine": ((0.85, 1.3), (12, 40)),
    "polar": ((0.85, 1.25), (15, 40)),
    "free_troposphere": ((0.85, 1.6), (25, 75)),
    "aged_remote": ((0.85, 1.4), (20, 60)),
    "coastal_shipping": ((0.9, 1.7), (15, 45)),
    "forest": ((1.0, 2.0), (15, 50)),
    "dust": ((0.9, 1.6), (25, 60)),
    "biomass_burning": ((1.2, 3.0), (25, 70)),
    "polluted_continental": ((1.2, 3.0), (25, 70)),
    "urban": ((1.5, 4.0), (20, 70)),
    "fresh_plume": ((1.5, 4.0), (20, 70)),
}
GAS_CLEAN = ("marine", "polar", "free_troposphere", "coastal_shipping", "aged_remote")
GAS_REACTIVE = ("NO", "NO2", "HNO3", "NH3", "HCl", "PAN", "ONIT")
# short-lived organic gases of the urban template in clean air: factor on the template
GAS_CLEAN_VOC = {"ISOP": 0.0, "ALD2": 0.1, "HCHO": 0.25, "PAR": 0.25, "AONE": 0.5, "ETH": 0.15,
                 "OLET": 0.1, "OLEI": 0.1, "TOL": 0.05, "XYL": 0.05}
# deposition velocities (cm s-1) by surface; no deposition in the free troposphere classes
DEP_V = {
    "land": {"HNO3": 2.0, "HCl": 2.0, "N2O5": 1.0, "HNO4": 1.0, "H2O2": 1.0, "NH3": 1.0,
             "H2SO4": 1.0, "MSA": 1.0, "HCOOH": 1.0, "RCOOH": 1.0, "SO2": 0.5, "HCHO": 0.5,
             "HONO": 0.5, "O3": 0.3, "CH3OOH": 0.3, "ETHOOH": 0.3, "ROOH": 0.3, "ONIT": 0.3,
             "PAN": 0.2, "NO2": 0.15},
    "desert": {"HNO3": 2.0, "HCl": 2.0, "N2O5": 1.0, "HNO4": 1.0, "H2O2": 0.5, "NH3": 0.3,
               "H2SO4": 1.0, "MSA": 1.0, "HCOOH": 0.5, "RCOOH": 0.5, "SO2": 0.3, "HCHO": 0.2,
               "HONO": 0.3, "O3": 0.1, "CH3OOH": 0.1, "ETHOOH": 0.1, "ROOH": 0.1, "ONIT": 0.1,
               "PAN": 0.05, "NO2": 0.05},
    "ocean": {"HNO3": 1.0, "HCl": 1.0, "N2O5": 1.0, "HNO4": 1.0, "H2O2": 1.0, "NH3": 0.5,
              "H2SO4": 1.0, "MSA": 1.0, "HCOOH": 1.0, "RCOOH": 1.0, "SO2": 0.5, "HCHO": 0.5,
              "HONO": 0.5, "O3": 0.04, "CH3OOH": 0.2, "ETHOOH": 0.2, "ROOH": 0.2, "ONIT": 0.02,
              "PAN": 0.02, "NO2": 0.02},
    "ice": {"HNO3": 0.5, "HCl": 0.5, "N2O5": 0.5, "HNO4": 0.5, "H2O2": 0.3, "NH3": 0.2,
            "H2SO4": 0.5, "MSA": 0.5, "HCOOH": 0.3, "RCOOH": 0.3, "SO2": 0.1, "HCHO": 0.1,
            "HONO": 0.1, "O3": 0.03, "CH3OOH": 0.05, "ETHOOH": 0.05, "ROOH": 0.05,
            "ONIT": 0.01, "PAN": 0.01, "NO2": 0.01},
}
DEP_SURFACE = {"urban": "land", "polluted_continental": "land", "forest": "land",
               "biomass_burning": "land", "fresh_plume": "land", "dust": "desert",
               "marine": "ocean", "coastal_shipping": "ocean", "polar": "ice"}
DEP_NIGHT_LAND = 0.3    # factor on the deposition velocity over land at night (stable air)


CO_SOUTH, CO_NORTH = 55.0, 120.0     # background CO of clean air (ppb) far south and north


def co_baseline(lat):
    """Background CO of clean air (ppb) by latitude, from CO_SOUTH to CO_NORTH."""
    return CO_SOUTH + (CO_NORTH - CO_SOUTH) / (1.0 + math.exp(-(lat - 10.0) / 12.0))


# Recipe setting gas_split: carbon monoxide, ozone, reactive nitrogen (with HCl) and ammonia
# have their own levels, and the reactive gases these ranges of factors on the template
GAS_GROUPS = ("co", "o3", "nox", "nh3")
GAS_REACTIVE_RANGE = {
    "marine": (0.003, 0.15), "polar": (0.003, 0.15), "free_troposphere": (0.003, 0.15),
    "aged_remote": (0.003, 0.15), "coastal_shipping": (0.01, 1.0), "forest": (0.02, 1.0),
    "dust": (0.02, 1.0), "biomass_burning": (0.1, 2.0), "fresh_plume": (0.1, 3.0),
    "polluted_continental": (0.3, 3.0), "urban": (0.3, 3.0)}


def gas_background(leg, sc):
    """Background gas mixing ratios (ppb) of a leg, at the gas level of its parcel."""
    if "gas_levels" in sc:
        return _gas_background_split(leg, sc["gas_levels"])
    u = sc.get("gas_level", 0.5)
    r = leg["regime"]
    mix = dict(GAS_BACK_TEMPLATE)
    if r in GAS_CLEAN:
        for s in GAS_REACTIVE:
            mix[s] *= 0.1
        for s, f in GAS_CLEAN_VOC.items():
            mix[s] *= f
    f = 10.0 ** (u - 0.5)
    for s in GAS_REACTIVE:
        mix[s] *= f
    (c0, c1), (o0, o1) = GAS_BG[r]
    mix["CO"] = co_baseline(leg["latitude"]) * c0 * (c1 / c0) ** u
    mix["O3"] = o0 * (o1 / o0) ** u
    if r in ("marine", "coastal_shipping", "polar"):
        mix["DMS"] = 0.05
    if "so2_back" in leg:
        mix["SO2"] = leg["so2_back"]
    return mix


def _gas_background_split(leg, level):
    """As gas_background, with a level for each of GAS_GROUPS."""
    r = leg["regime"]
    mix = gas_background(leg, dict(gas_level=0.5))
    lo, hi = GAS_REACTIVE_RANGE[r]
    for s in GAS_REACTIVE:
        u = level["nh3" if s == "NH3" else "nox"]
        mix[s] = GAS_BACK_TEMPLATE[s] * lo * (hi / lo) ** u
    (c0, c1), (o0, o1) = GAS_BG[r]
    mix["CO"] = co_baseline(leg["latitude"]) * c0 * (c1 / c0) ** level["co"]
    mix["O3"] = o0 * (o1 / o0) ** level["o3"]
    return mix


def mix_gas(back, other, share, ref=None):
    """The background plus a share of the excess of another gas state over a reference: the
    background itself, or ref, the drawn background of the other state."""
    if ref is None:
        ref = back
    return {s: max(v + share * (other.get(s, v) - ref.get(s, v)), 0.0) for s, v in back.items()}


def gas_loss(sc, seg, opts, t):
    """Loss exponents (1) by species from the start of segment seg to time t (s) into it:
    dry deposition (velocity over the mixing height) and washout of HCl in rain."""
    seg_s = opts["seg_h"] * 3600.0
    leg = leg_for_seg(sc, seg)
    out = {}
    surf = DEP_SURFACE.get(leg["regime"])
    if surf is not None:
        n = max(1, int(round(t / 600.0)))
        dt = t / n
        x = 0.0
        for i in range(n):
            ta = seg * seg_s + (i + 0.5) * dt
            h = local_hour(sc, ta)
            night = DEP_NIGHT_LAND if surf in ("land", "desert") and not 7.0 <= h < 19.0 else 1.0
            x += night * dt / height(sc, ta)
        for s, v in DEP_V[surf].items():
            out[s] = sc.get("dep_factor", 1.0) * v * 1e-2 * x
    for e in sc.get("events", {}).get(str(seg), []):
        d = min(e["t1"], t) - min(e["t0"], t)
        if e.get("rate_gas", 0.0) > 0 and d > 0:
            out["HCl"] = out.get("HCl", 0.0) + e["rate_gas"] * d
    return out


def apply_gas_loss(sdir, sc, seg, opts):
    """Apply gas_loss to the outputs of a finished segment, in place. The outputs are at
    multiples of the output interval; the first one is the state at the start. Returns the
    loss exponents of the last output."""
    import netCDF4
    leg = leg_for_seg(sc, seg)
    t_out = leg.get("t_output", opts["t_output"])
    outs = sorted(f for f in os.listdir(os.path.join(sdir, "out")) if f.endswith(".nc"))
    loss = {}
    for f in outs:
        t = (int(f[:-3].split("_")[-1]) - 1) * t_out
        if t <= 0:
            continue
        loss = gas_loss(sc, seg, opts, min(t, opts["seg_h"] * 3600.0))
        if not loss:
            continue
        with NC_LOCK, netCDF4.Dataset(os.path.join(sdir, "out", f), "r+") as d:
            names = [n.strip() for n in d.variables["gas_species"].getncattr("names").split(",")]
            g = d.variables["gas_mixing_ratio"][:]
            for s, x in loss.items():
                if s in names:
                    g[names.index(s)] *= math.exp(-x)
            d.variables["gas_mixing_ratio"][:] = g
    return loss   # of the last output


SPEC = """run_type particle
output_prefix out/seg
n_repeat 1
n_part {n_part}
restart {restart}
{weighting}
t_max {t_max:.0f}
del_t {del_t:.0f}
t_output {t_output:.0f}
t_progress 0

do_camp_chem no
do_tchem no
{init}
temp_profile ../temp.dat
pressure_profile ../pres.dat
height_profile ../height.dat
gas_emissions ../gas_emit.dat
gas_background gas_back.dat
aero_emissions ../aero_emit.dat
aero_background aero_back.dat
loss_function drydep
drydep_use_defaults yes

rel_humidity {rh:.6f}
latitude {lat:.4f}
longitude 0
altitude 0
start_time {start_time:.0f}
start_day {start_day}

do_coagulation yes
coag_kernel brown
do_condensation no
do_mosaic {mosaic}
{optical}do_nucleation {nucleation}
{nucleate}do_immersion_freezing no

rand_init {rand_init}
allow_doubling yes
allow_halving yes
record_removals no
do_parallel no
{scav}"""


def write_segment(sdir, sc, seg, opts, restart_file=None, init_dist_writer=None,
                  init_gas=None, back_dist_writer=None, back_gas=None, rand_init=1):
    """Write the spec and per-segment files of one segment of a parcel.

    restart_file: previous segment's final output (later segments), or None (first segment,
    then init_dist_writer(path) writes the initial aerosol and init_gas gives the gases).
    back_dist_writer(path) writes the background aerosol distribution; back_gas (ppb) the
    background gases.
    """
    os.makedirs(os.path.join(sdir, "out"), exist_ok=True)
    seg_s = opts["seg_h"] * 3600.0
    t0 = seg * seg_s
    leg = leg_for_seg(sc, seg)
    with open(os.path.join(sdir, "aero_back.dat"), "w") as f:
        f.write("# time (s)\n# rate (s^{-1})\n# aerosol distribution filename\n"
                f"time 0\nrate {leg['dilution']:.4e}\ndist aero_back_dist.dat\n")
    back_dist_writer(os.path.join(sdir, "aero_back_dist.dat"))
    write_gas_state_file(os.path.join(sdir, "gas_back.dat"), back_gas, rate=leg["dilution"])
    events = sc.get("events", {}).get(str(seg), []) if opts.get("events", True) else []
    scav = ""
    if events:
        write_scav_profile(os.path.join(sdir, "scav.dat"), events)
        # PartMC reads do_scavenging last, after do_parallel, so it is optional
        scav = "do_scavenging yes\nscavenging_profile scav.dat\n"
    if restart_file is None:
        init_dist_writer(os.path.join(sdir, "aero_init_dist.dat"))
        write_gas_state_file(os.path.join(sdir, "gas_init.dat"), init_gas)
        init = ("gas_data ../gas_data.dat\ngas_init gas_init.dat\n\n"
                "aerosol_data ../aero_data.dat\ndo_fractal no\n"
                "aerosol_init aero_init_dist.dat\n")
        restart = "no"
        weighting = "do_select_weighting yes\nweight_type nummass\n"
    else:
        init = ""
        restart = f"yes\nrestart_file {restart_file}"
        weighting = ""
    nucleate = opts["nucleation"] and leg.get("nucleate_coeff", 0) > 0
    spec = SPEC.format(
        n_part=opts["n_part"], restart=restart, weighting=weighting, t_max=seg_s,
        del_t=opts["del_t"], t_output=leg.get("t_output", opts["t_output"]), init=init,
        rh=rh_at(sc, t0) if restart_file is None else restart_rh(sc, seg, t0), lat=leg["latitude"], start_time=sc["start_hour"] * 3600.0,
        start_day=sc["start_day"], scav=scav,
        mosaic="yes" if opts["mosaic"] else "no",
        optical="do_optical no\n" if opts["mosaic"] else "",
        nucleation="yes" if nucleate else "no",
        nucleate=(f"nucleate kinetic\nnucleate_coeff {leg['nucleate_coeff']:.4e}\n"
                  f"nucleate_diam {leg.get('nucleate_diam', 1e-9):.4e}\n"
                  f"nucleate_growth_rate {leg.get('nucleate_growth_rate', 1e-12):.4e}\n"
                  if nucleate else ""),
        rand_init=rand_init)
    with open(os.path.join(sdir, "run.spec"), "w") as f:
        f.write(spec)


def restart_rh(sc, seg, t0):
    """Relative humidity for the spec of a restarted segment.

    On restart PartMC takes temperature and pressure from the restart file but relative
    humidity from the spec, and at its first step moves to the profile's temperature and
    pressure while conserving water vapor. Within a leg the profiles are continuous and this is
    rh_at(t0). At the start of a new leg the profiles step from the old leg's values to the new
    ones (see _hours), so the spec value is set such that the new leg starts at its own
    humidity: without this a cold leg after a warm humid one starts far above saturation."""
    leg = leg_for_seg(sc, seg)
    if seg == 0 or seg != leg["seg0"]:
        return rh_at(sc, t0)
    t_old, t_new = temperature(sc, t0 - 1.0), temperature(sc, t0 + 1.0)
    p_old, p_new = leg_at(sc, t0 - 1.0)[0]["pressure"], leg["pressure"]
    return rh_at(sc, t0 + 1.0) * sat_vapor_pressure(t_new) / sat_vapor_pressure(t_old) \
        * p_old / p_new


def check_output(nc_path):
    """True if an output state is physically usable: finite particle masses and number
    concentrations, and relative humidity below 1.2 (PartMC has no cloud condensation, so a
    higher value means the state is broken)."""
    import netCDF4
    with NC_LOCK, netCDF4.Dataset(nc_path) as d:
        v = d.variables
        rh = float(v["relative_humidity"][:])
        if not (np.isfinite(rh) and 0.0 <= rh < 1.2):
            return False
        if "aero_particle" in d.dimensions and len(d.dimensions["aero_particle"]) > 0:
            if not (np.isfinite(np.asarray(v["aero_particle_mass"][:], dtype=float)).all()
                    and np.isfinite(np.asarray(v["aero_num_conc"][:], dtype=float)).all()):
                return False
    return True


def write_scav_profile(path, events):
    """Step profile of cloud supersaturation and scavenging rates for one segment (PartMC
    do_scavenging). Each value holds from its time to the next."""
    keys = ("supersat", "rate_act", "rate_int", "rate_aq", "rate_gas")
    times, vals = [0.0], [[0.0] * len(keys)]
    for e in events:
        if e["t0"] > times[-1]:
            times.append(e["t0"])
            vals.append([e[k] for k in keys])
        else:
            vals[-1] = [e[k] for k in keys]
        times.append(e["t1"])
        vals.append([0.0] * len(keys))
    with open(path, "w") as f:
        f.write("# time (s)\n# supersat (1)\n# rate_act, rate_int, rate_aq, rate_gas (s^-1)\n")
        f.write("time " + " ".join(f"{t:.0f}" for t in times) + "\n")
        for i, k in enumerate(keys):
            f.write(f"{k} " + " ".join(f"{v[i]:.4e}" for v in vals) + "\n")


def pack_segment(sdir):
    """Shrink a finished segment to a few files: its inputs and log go into inputs.tar.gz
    (enough to replay it) and its first output, which is the restart or initial state written
    again at t = 0, is removed."""
    import tarfile
    files = sorted(f for f in os.listdir(sdir) if os.path.isfile(os.path.join(sdir, f))
                   and f != "inputs.tar.gz")
    with tarfile.open(os.path.join(sdir, "inputs.tar.gz"), "w:gz") as t:
        for f in files:
            t.add(os.path.join(sdir, f), arcname=f)
    for f in files:
        os.remove(os.path.join(sdir, f))
    outs = sorted(f for f in os.listdir(os.path.join(sdir, "out")) if f.endswith(".nc"))
    if len(outs) > 1 and outs[0].endswith("_00000001.nc"):
        os.remove(os.path.join(sdir, "out", outs[0]))


def unpack_segment(sdir):
    """Restore the inputs of a packed segment (no-op for an unpacked one)."""
    import tarfile
    tar = os.path.join(sdir, "inputs.tar.gz")
    if os.path.exists(tar):
        with tarfile.open(tar) as t:
            t.extractall(sdir, filter="data")


def last_output(sdir):
    files = sorted(f for f in os.listdir(os.path.join(sdir, "out")) if f.endswith(".nc"))
    return os.path.join(sdir, "out", files[-1]) if files else None


def read_n100(nc_path):
    """Number concentration (m-3) of particles above 100 nm dry diameter in a PartMC output."""
    import math
    import netCDF4
    import numpy as np
    with NC_LOCK, netCDF4.Dataset(nc_path) as d:
        v = d.variables
        names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
        if "aero_particle" not in d.dimensions or len(d.dimensions["aero_particle"]) == 0:
            return 0.0
        mass = np.asarray(v["aero_particle_mass"][:], dtype=float)
        if mass.shape[1] != len(names):
            mass = mass.T
        n = np.asarray(v["aero_num_conc"][:], dtype=float)
        rho = np.asarray(v["aero_density"][:], dtype=float)
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    vdry = (mass[:, dry] / rho[None, dry]).sum(axis=1)
    ddry = (6 * vdry / math.pi) ** (1 / 3)
    return float(n[ddry > 1e-7].sum())


def read_gas(nc_path):
    """Gas mixing ratios (ppb) of a PartMC output file, as a dict."""
    import netCDF4
    with NC_LOCK, netCDF4.Dataset(nc_path) as d:
        names = d.variables["gas_species"].getncattr("names").split(",")
        mix = d.variables["gas_mixing_ratio"][:]
    return {n.strip(): float(v) for n, v in zip(names, mix)}
