"""Benchmark the library against ATom (2016-2018) in situ aerosol observations.

ATom flew vertical profiles over the remote Pacific and Atlantic from 0.2 to 12 km. The
comprehensive aerosol product (one-minute samples) gives dry size distributions at STP, split
by single-particle (PALMS) type, plus CCN, AMS composition and kappa; the merged files give SP2
refractory BC mass. Only samples below the library's top (pressure > 650 hPa) are used.

    python -m scenlib.obs_atom atom ATOM_DIR --out atom.npz        # reduce the observations
    python -m scenlib.obs_atom lib RUNS --enses 301-316 --out lib_atom.npz   # same quantities
    python -m scenlib.obs_atom compare atom.npz lib_atom.npz       # tables

Quantities, defined the same way for both (number concentrations at STP, 273.15 K and
1013.25 hPa; dry diameters):
  N_ait, N_acc          number 12-80 nm and 80-1000 nm
  ccn01_acc             CCN at 0.1% / N_acc;  ccn1_fine: CCN at 1% / (N_ait + N_acc)
  kappa_nr              volume-weighted kappa of the non-refractory submicron material
                        (sulfate, nitrate, ammonium, MSA, organics), as from an AMS
  nr_mass, *_frac_nr    non-refractory mass and its composition, as from an AMS or ACSM: the
                        library counts the particles below 1 um vacuum aerodynamic diameter
                        (dry diameter times the particle's dry density over 1000 kg m-3, spheres),
                        the size range the aerodynamic lens transmits
  f_<type>              number fraction of 200-1000 nm particles by single-particle type,
                        PALMS-like: dust (mineral >= 5% of dry mass), salt (Na >= 1.5%),
                        bb (contains biomass-burning material), ec (BC >= 20%), comb (contains
                        ship-exhaust material), so (the rest: sulfate-organic)
  bc_sp2                rBC mass in cores of 90-550 nm mass-equivalent diameter, ng m-3
  f_rbc                 number fraction of 80-1000 nm particles with a 90-550 nm rBC core.
                        For ATom, estimated from bc_sp2 and an assumed rBC core size
                        distribution (see compare --rbc-cmd, --rbc-sg); the library gives
                        both the true value and the same estimate, which tests the estimate.
  dip                   Hoppel-minimum depth: lowest dN/dlogD in 40-120 nm over the smaller of
                        the Aitken (15-60 nm) and accumulation (100-400 nm) peaks. It is a
                        shape descriptor, not a test for two modes: a single mode that peaks
                        above 60 nm also gives a low value
  dip2                  depth of the minimum between two modes: lowest dN/dlogD between the
                        maximum in 15-80 nm and the maximum in 80-400 nm, over the smaller of
                        the two maxima (1 if there is no minimum between them); < 0.7 is bimodal
"""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

P_STP, T_STP = 101325.0, 273.15
RHO_BC = 1800.0
TYPES = ("dust", "salt", "bb", "ec", "comb", "so")
ATOM_TYPES = dict(dust="dust", salt="SS", bb="BB", ec="EC", comb="comb", so="sulf_org")
NR = ("SO4", "NO3", "NH4", "MSA", "ARO1", "ARO2", "ALK1", "OLE1", "API1", "API2", "LIM1",
      "LIM2", "OC")
A_KELVIN = 4 * 0.072 * 0.018 / (8.314 * 298.15 * 1000.0)


def _edges(dmid):
    lg = np.log10(dmid)
    mid = (lg[1:] + lg[:-1]) / 2
    return 10 ** np.concatenate([[2 * lg[0] - mid[0]], mid, [2 * lg[-1] - mid[-1]]])


def _smooth(y, dmid=None, width=0.08):
    """Gaussian smoothing in log10 D, standard deviation width (decades). It is applied to the
    observed and the library spectra alike; for the library it also removes the sampling noise
    of the computational particles, which otherwise makes single empty bins look like minima."""
    y = np.asarray(y, dtype=float)
    if dmid is None:
        z = np.pad(y, 1, mode="edge")
        return 0.25 * z[:-2] + 0.5 * z[1:-1] + 0.25 * z[2:]
    step = np.median(np.diff(np.log10(dmid)))
    h = max(1, int(round(3 * width / step)))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) * step / width) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(y, h, mode="edge"), k, mode="valid")


def hoppel_dip(dndlog, dmid):
    """Depth of the Hoppel minimum (see module doc) of a dN/dlogD on bins at dmid (m)."""
    y = _smooth(np.nan_to_num(dndlog), dmid)
    a = y[(dmid >= 15e-9) & (dmid <= 60e-9)].max(initial=0)
    c = y[(dmid >= 100e-9) & (dmid <= 400e-9)].max(initial=0)
    m = y[(dmid >= 40e-9) & (dmid <= 120e-9)].min(initial=np.inf)
    return m / min(a, c) if min(a, c) > 0 else np.nan


def two_mode_dip(dndlog, dmid, lo=15e-9, split=80e-9, hi=400e-9):
    """Depth of the minimum between the Aitken and accumulation modes of a dN/dlogD (bins at
    dmid, m): the lowest value between the maximum in [lo, split) and the maximum in [split, hi],
    over the smaller of the two maxima. It is 1 if there is no minimum between them, as for a
    single mode, whose maximum on the other side of the split lies at the split."""
    y = _smooth(np.nan_to_num(dndlog), dmid)
    ia = np.flatnonzero((dmid >= lo) & (dmid < split))
    ic = np.flatnonzero((dmid >= split) & (dmid <= hi))
    if not len(ia) or not len(ic):
        return np.nan
    a, c = ia[np.argmax(y[ia])], ic[np.argmax(y[ic])]
    top = min(y[a], y[c])
    return float(y[a:c + 1].min() / top) if top > 0 else np.nan


# observations -------------------------------------------------------------------------------

def atom(a):
    import datetime
    import netCDF4
    f = netCDF4.Dataset(os.path.join(a.atom, "ATom_Aerosol_Properties_V2", "ATom_60s_aerosol_data.nc"))
    g = lambda k: np.asarray(f[k][:].filled(np.nan) if np.ma.isMA(f[k][:]) else f[k][:], dtype=float)
    p = g("ambient_pressure")
    keep = p > a.pmin
    dmid = g("Diameter") * 1e-6
    edges = _edges(dmid)
    dlog = np.diff(np.log10(edges))
    out = dict(pressure=p * 100, altitude=g("gps_altitude"), lat=g("latitude"), lon=g("longitude"),
               rh=g("RHw_DLH"), co=g("CO"), kappa_nr=g("kappa_ams"),
               N_ait=g("num_Aitken"), N_acc=g("num_accum"))
    nrm = g("oa_fine_calc") + g("sulfate_fine_calc") + g("nitrate_calc") + g("ammonium_calc")
    out["nr_mass"] = nrm
    out["org_frac_nr"] = g("oa_fine_calc") / nrm
    out["so4_frac_nr"] = g("sulfate_fine_calc") / nrm
    out["ccn01_acc"] = g("CCN_010") / out["N_acc"]
    out["ccn1_fine"] = g("CCN_100") / (out["N_ait"] + out["N_acc"])
    tot = g("dndlogd")
    sel = (dmid >= 200e-9) & (dmid <= 1000e-9)
    den = (tot[:, sel] * dlog[sel]).sum(1)
    for t, k in ATOM_TYPES.items():
        out["f_" + t] = (g(k + "_dndlogd")[:, sel] * dlog[sel]).sum(1) / den
    out["dip"] = np.array([hoppel_dip(r, dmid) for r in tot])
    out["dip2"] = np.array([two_mode_dip(r, dmid) for r in tot])
    # SP2 rBC mass from the 10 s merges, averaged over each one-minute sample
    t0 = (datetime.datetime(2016, 1, 1) - datetime.datetime(1904, 1, 1)).total_seconds()
    t60 = g("DateTime_UTC") - t0
    ts, bs = [], []
    for k in range(1, 5):
        m = netCDF4.Dataset(os.path.join(a.atom, "ATom_merge_V2", f"MER10_DC8_ATom-{k}_V2.nc"))
        ts.append(np.asarray(m["time"][:], dtype=float))
        b = m["SP2-BC/BC_mass_90_550_nm"][:]
        bs.append(np.asarray(b.filled(np.nan) if np.ma.isMA(b) else b, dtype=float))
    ts, bs = np.concatenate(ts), np.concatenate(bs)
    bs[bs < -1] = np.nan
    order = np.argsort(t60)
    tsorted = t60[order]
    j = np.searchsorted(tsorted, ts)
    j0 = np.clip(j - 1, 0, len(tsorted) - 1)
    j1 = np.clip(j, 0, len(tsorted) - 1)
    near = np.where(np.abs(ts - tsorted[j0]) <= np.abs(ts - tsorted[j1]), j0, j1)
    ok = (np.abs(ts - tsorted[near]) <= 30) & np.isfinite(bs)
    s = np.bincount(near[ok], weights=bs[ok], minlength=len(t60))
    c = np.bincount(near[ok], minlength=len(t60))
    bc = np.full(len(t60), np.nan)
    bc[order] = np.where(c >= 3, s / np.maximum(c, 1), np.nan)
    out["bc_sp2"] = bc
    out = {k: v[keep] for k, v in out.items()}
    np.savez_compressed(a.out, dndlog=tot[keep], dmid=dmid, **out)
    print(f"wrote {a.out}: {keep.sum()} one-minute samples at p > {a.pmin:g} hPa "
          f"({np.isfinite(out['bc_sp2']).sum()} with SP2 BC)")


# library ------------------------------------------------------------------------------------

def _lib_state(args):
    path, dmid = args
    from .archive import open_nc
    with open_nc(path) as d:
        v = d.variables
        names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
        mass = np.asarray(v["aero_particle_mass"][:], dtype=float)
        if mass.shape[1] != len(names):
            mass = mass.T
        n = np.asarray(v["aero_num_conc"][:], dtype=float)
        rho = np.asarray(v["aero_density"][:], dtype=float)
        kap = np.asarray(v["aero_kappa"][:], dtype=float)
        T, P = float(v["temperature"][...]), float(v["pressure"][...])
        src = [s.strip() for s in v["aero_source"].getncattr("names").split(",")]
        if "aero_component_start_ind" in v:
            start = np.asarray(v["aero_component_start_ind"][:]) - 1
            clen = np.asarray(v["aero_component_len"][:])
            # PartMC numbers the sources from 1 (aero_data_source_by_name)
            csrc = np.asarray(v["aero_component_source_num"][:]) - 1
        else:                           # older PartMC: original-particle counts by source
            norig = np.asarray(v["aero_n_orig_part"][:])
            if norig.shape[0] != len(src):
                norig = norig.T
            pi, si = np.nonzero(norig.T > 0)          # particle-major: (particle, source) pairs
            clen = np.bincount(pi, minlength=len(n))
            start = np.concatenate([[0], np.cumsum(clen)[:-1]])
            csrc = si
    return lib_quantities(mass, n, rho, kap, names, T, P, src, start, clen, csrc, dmid)


def lib_quantities(mass, n, rho, kap, names, T, P, src, start, clen, csrc, dmid):
    """ATom-like quantities of one library state (see module doc), and its dN/dlogD.

    csrc holds the source of each component as an index into src that starts at 0."""
    idx = {s: i for i, s in enumerate(names)}
    col = lambda ss: [idx[s] for s in ss if s in idx]
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    n = n * (P_STP / P) * (T / T_STP)
    vol = mass / rho[None, :]
    vdry = vol[:, dry].sum(1)
    mdry = mass[:, dry].sum(1)
    d = (6 * vdry / math.pi) ** (1 / 3)
    edges = _edges(dmid)
    dndlog = np.histogram(d, bins=edges, weights=n)[0] / 1e6 / np.diff(np.log10(edges))
    r = {}
    ait = (d >= 12e-9) & (d < 80e-9)
    acc = (d >= 80e-9) & (d < 1e-6)
    r["N_ait"], r["N_acc"] = n[ait].sum() / 1e6, n[acc].sum() / 1e6
    kp = (vol[:, dry] * kap[dry][None, :]).sum(1) / vdry
    sc = np.sqrt(4 * A_KELVIN ** 3 / (27 * np.maximum(kp, 1e-4) * d ** 3))
    r["ccn01_acc"] = n[sc <= 0.001].sum() / 1e6 / max(r["N_acc"], 1e-30)
    r["ccn1_fine"] = n[sc <= 0.01].sum() / 1e6 / max(r["N_ait"] + r["N_acc"], 1e-30)
    # for the ARM sites (SMPS to 500 nm): N 80-500 nm, CCN at 0.1-1%, and the CCN-derived
    # kappa: the kappa a population of the same sizes but uniform composition needs to give the
    # same CCN at 0.2% (activation diameter from the number above it)
    r["N_acc500"] = n[(d >= 80e-9) & (d < 500e-9)].sum() / 1e6
    for s in (0.1, 0.2, 0.4, 1.0):
        r[f"CCN_{s:g}"] = n[sc <= s / 100].sum() / 1e6
    o = np.argsort(d)[::-1]
    cum = np.cumsum(n[o]) / 1e6
    k = np.searchsorted(cum, r["CCN_0.2"])
    if 0 < r["CCN_0.2"] and k < len(o):
        dc = d[o][k]
        r["kappa_ccn02"] = 4 * A_KELVIN ** 3 / (27 * dc ** 3 * 0.002 ** 2)
    nr = col(NR)
    sub = d * mdry / np.maximum(vdry, 1e-300) / 1000.0 < 1e-6   # AMS/ACSM: PM1 vacuum aerodynamic
    vnr = (n[sub, None] * vol[sub][:, nr])
    r["kappa_nr"] = (vnr * kap[nr][None, :]).sum() / max(vnr.sum(), 1e-300)
    # submicron non-refractory composition (AMS/ACSM-like) and BC share, mass at STP
    msub = lambda ss: (n[sub] * mass[sub][:, col(ss)].sum(1)).sum() * 1e9
    m_org = msub(NR[4:])
    m_nr = msub(NR)
    r["nr_mass"] = m_nr
    r["org_frac_nr"] = m_org / max(m_nr, 1e-30)
    r["so4_frac_nr"] = msub(("SO4", "MSA")) / max(m_nr, 1e-30)
    r["no3_frac_nr"] = msub(("NO3",)) / max(m_nr, 1e-30)
    m_bc = msub(("BC",))
    r["bc_frac_pm1"] = m_bc / max(m_nr + m_bc, 1e-30)
    # single-particle types, 200-1000 nm
    if len(csrc) and (csrc.min() < 0 or csrc.max() >= len(src)):
        raise ValueError(f"source index out of range: {csrc.min()}..{csrc.max()} for {len(src)} sources")
    srcname = np.array(src)[csrc] if len(csrc) else np.array([])
    pid = np.repeat(np.arange(len(n)), clen)
    has = lambda key: np.bincount(pid, weights=np.char.find(srcname.astype(str), key) >= 0,
                                  minlength=len(n)) > 0
    dust = mass[:, col(("OIN", "CO3", "Ca"))].sum(1) >= 0.05 * mdry
    # sea salt by its sodium (Na is about 30% of sea-salt mass): Na >= 1.5% of the dry mass,
    # i.e. at least about 5% sea salt. Chloride alone (e.g. ammonium chloride) is not sea salt.
    salt = mass[:, col(("Na",))].sum(1) >= 0.015 * mdry
    bb = has("biomass")
    bcm = mass[:, idx["BC"]] if "BC" in idx else np.zeros(len(n))
    ec = bcm >= 0.2 * mdry
    comb = has("shipping")
    t = np.select([dust, salt, bb, ec, comb], [0, 1, 2, 3, 4], 5)
    big = (d >= 200e-9) & (d <= 1e-6)
    nb = max(n[big].sum(), 1e-300)
    for k, name in enumerate(TYPES):
        r["f_" + name] = n[big & (t == k)].sum() / nb
    # SP2-like rBC
    dc = (6 * bcm / (math.pi * RHO_BC)) ** (1 / 3)
    core = (dc >= 90e-9) & (dc <= 550e-9)
    r["bc_sp2"] = (n * bcm)[core].sum() * 1e12
    r["f_rbc_true"] = n[acc & core].sum() / max(n[acc].sum(), 1e-300)
    r["m_core_mean"] = (n * bcm)[core].sum() / max(n[core].sum(), 1e-300)
    r["dip"] = hoppel_dip(dndlog, dmid)
    r["dip2"] = two_mode_dip(dndlog, dmid)
    r.update(extra_quantities(mass, n, vol, vdry, mdry, d, kap, names, idx, col, dndlog, dmid))
    r["pressure"], r["temperature"] = P, T
    return r, dndlog


GF_NH, GF_LH, GF_SS = 1.11, 1.33, 1.85     # HTDMA group bounds at 100 nm, 90% RH (Swietlicki 2008)


def extra_quantities(mass, n, vol, vdry, mdry, d, kap, names, idx, col, dndlog, dmid):
    """Quantities for the published targets (scenlib.obs_lit): n is at STP (m-3)."""
    from .diagnostics import mixing_state_index
    r = {}
    r["N_tot10"] = n[d >= 10e-9].sum() / 1e6
    r["N50"] = n[d >= 50e-9].sum() / 1e6
    r["N100"] = n[d >= 100e-9].sum() / 1e6
    y = _smooth(dndlog, dmid)
    ia = np.where((dmid >= 15e-9) & (dmid <= 90e-9))[0]
    ic = np.where((dmid > 90e-9) & (dmid <= 500e-9))[0]
    r["d_ait_peak"] = dmid[ia[np.argmax(y[ia])]] * 1e9
    r["d_acc_peak"] = dmid[ic[np.argmax(y[ic])]] * 1e9
    ib = np.where((dmid >= r["d_ait_peak"] * 1e-9) & (dmid <= r["d_acc_peak"] * 1e-9))[0]
    r["d_hoppel"] = dmid[ib[np.argmin(y[ib])]] * 1e9 if len(ib) > 2 else np.nan
    # HTDMA at 100 nm dry (90-110 nm), 90% RH, Kelvin effect ignored: Gf^3 = 1 + 9 kappa
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    kp = (vol[:, dry] * kap[dry][None, :]).sum(1) / vdry
    gf = (1 + 9 * kp) ** (1 / 3)
    h = (d >= 90e-9) & (d <= 110e-9)
    nh = max(n[h].sum(), 1e-300)
    grp = np.digitize(gf, [GF_NH, GF_LH, GF_SS])
    for g, name in enumerate(("nh", "lh", "mh", "ss")):
        sel = h & (grp == g)
        r[f"htdma_{name}"] = n[sel].sum() / nh
        r[f"gf_{name}"] = (n[sel] * gf[sel]).sum() / n[sel].sum() if n[sel].sum() > 0 else np.nan
    r["gf_mean"] = (n[h] * gf[h]).sum() / nh
    # AMS-convention kappa of the non-refractory submicron material: all organics 0.1
    nr = col(NR)
    kams = np.array([0.1 if names[i] not in ("SO4", "NO3", "NH4", "MSA") else kap[i] for i in nr])
    sub = d * mdry / np.maximum(vdry, 1e-300) / 1000.0 < 1e-6   # AMS/ACSM: PM1 vacuum aerodynamic
    vnr = n[sub, None] * vol[sub][:, nr]
    r["kappa_nr_ams"] = (vnr * kams[None, :]).sum() / max(vnr.sum(), 1e-300)
    # chi over five AMS/SP-AMS-like species groups, 100-1000 nm
    acc = (d >= 100e-9) & (d < 1e-6)
    G = np.stack([mass[:, col(("SO4", "MSA"))].sum(1), mass[:, col(("NO3",))].sum(1),
                  mass[:, col(("NH4",))].sum(1), mass[:, col(NR[4:])].sum(1),
                  mass[:, col(("BC",))].sum(1)], axis=1)[acc]
    r["chi_ams5"] = mixing_state_index(G, n[acc]) if acc.sum() > 1 and G.sum() > 0 else np.nan
    # PM2.5 dust and sea salt, ug m-3 at STP
    pm25 = d < 2.5e-6
    r["dust_pm25"] = (n[pm25] * mass[pm25][:, col(("OIN", "CO3", "Ca"))].sum(1)).sum() * 1e9
    r["salt_pm25"] = (n[pm25] * mass[pm25][:, col(("Na", "Cl"))].sum(1)).sum() * 1e9
    # BC-containing fractions under other published definitions: any detectable core (>= 0.5 fg)
    # of particles above 100 nm, and of particles above 175 nm (an SP2 scattering cut)
    bcm = mass[:, idx["BC"]] if "BC" in idx else np.zeros(len(n))
    det = bcm >= 0.5e-18
    # rBC core size distribution, 70-850 nm mass-equivalent diameter: count and mass medians,
    # and the diameter of the mean-mass core
    dc = (6 * bcm / (math.pi * RHO_BC)) ** (1 / 3)
    c = (dc >= 70e-9) & (dc <= 850e-9)
    if n[c].sum() > 0:
        o = np.argsort(dc[c])
        for key, w in (("rbc_cmd", n[c][o]), ("rbc_mmd", (n * bcm)[c][o])):
            cw = np.cumsum(w)
            r[key] = float(np.interp(0.5 * cw[-1], cw, dc[c][o])) * 1e9
        r["rbc_dmm"] = (6 * (n * bcm)[c].sum() / n[c].sum() / (math.pi * RHO_BC)) ** (1 / 3) * 1e9
    for lo, key in ((100e-9, "f_rbc_gt100"), (175e-9, "f_rbc_gt175"), (64e-9, "f_rbc_gt64")):
        big = d >= lo
        r[key] = n[big & det].sum() / max(n[big].sum(), 1e-300)
    return r


def lib(a):
    import pandas as pd
    from .export import _enses
    rows = []
    if a.files:                         # another library as loose files (the urban-plume library)
        files = [l.strip() for l in open(a.files) if l.strip()]
        rows.append(pd.DataFrame(dict(file=files, ens=0, regime=a.regime, w_airmass=1.0)))
    for e in ([] if a.files else _enses(a.enses)):
        d = os.path.join(a.runs, f"ens{e:03d}")
        files = pd.read_csv(os.path.join(d, "diag_depth2.csv"), usecols=["file"])["file"]
        log = pd.read_json(os.path.join(d, "log.jsonl"), lines=True)
        log = log[log.rc == 0].set_index(["pid", "seg"])
        key = files.str.extract(r"/p(\d{5})/s(\d{2})/out/").astype(int)
        lr = log.loc[list(zip(key[0], key[1]))]
        rows.append(pd.DataFrame(dict(file=files.values, ens=e, regime=lr.regime.values,
                                      w_airmass=lr.w_airmass.values)))
    df = pd.concat(rows, ignore_index=True)
    total = df.groupby("regime").size()
    df = df.sample(frac=1.0, random_state=a.seed).groupby("regime").head(a.per_class)
    df["w"] = df.w_airmass * df.regime.map(total / df.groupby("regime").size())
    df = df.sort_values("file").reset_index(drop=True)
    dmid = np.load(a.atom)["dmid"]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(_lib_state, [(f, dmid) for f in df["file"]], chunksize=16))
    q = pd.DataFrame([r[0] for r in res])
    df = pd.concat([df, q], axis=1)
    np.savez_compressed(a.out, dndlog=np.stack([r[1] for r in res]), dmid=dmid,
                        meta=df.to_json(orient="records"))
    print(f"wrote {a.out}: {len(df)} library states")


# comparison ---------------------------------------------------------------------------------

def rbc_mean_core_mass(cmd, sg, lo=90e-9, hi=550e-9):
    """Mean mass of rBC cores between lo and hi (mass-equivalent diameter) for a lognormal
    number distribution with count median diameter cmd and geometric width sg."""
    x = np.linspace(np.log(lo), np.log(hi), 400)
    w = np.exp(-0.5 * ((x - math.log(cmd)) / math.log(sg)) ** 2)
    m = RHO_BC * math.pi / 6 * np.exp(3 * x)
    return (w * m).sum() / w.sum()


def _wq(x, w, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if ok.sum() < 5:
        return [np.nan] * len(qs)
    o = np.argsort(x[ok])
    c = np.cumsum(w[ok][o])
    return list(np.interp(np.array(qs) * c[-1], c, x[ok][o]))


BANDS = [("p>900 hPa", 900e2, 2e5), ("750-900", 750e2, 900e2), ("650-750", 650e2, 750e2)]
LATS = [("tropics", 0, 23.5), ("midlat", 23.5, 60), ("polar", 60, 91)]
REMOTE = ("marine", "polar", "free_troposphere")
# tolerances for the joint coverage test: log10 for N, absolute for fractions and kappa;
# type fractions as log10(f + 0.003)
# f_bb is left out: the library marks biomass-burning particles only by emission source, which
# misses biomass-burning material in its aged background modes
TOL = dict(N_ait=0.2, N_acc=0.2, ccn01_acc=0.1, kappa_nr_ams=0.1, f_dust=0.3, f_salt=0.3, dip=0.2)


def _tx(k, x):
    if k.startswith("N_"):
        return np.log10(np.maximum(x, 1e-3))
    if k.startswith("f_"):
        return np.log10(x + 0.003)
    return x


def compare(a):
    import pandas as pd
    from scipy.spatial import cKDTree
    o = dict(np.load(a.atom))
    ob = pd.DataFrame({k: v for k, v in o.items() if v.ndim == 1 and len(v) == len(o["pressure"])})
    L = np.load(a.lib)
    lb = pd.read_json(__import__("io").StringIO(str(L["meta"])))
    m_core = rbc_mean_core_mass(a.rbc_cmd * 1e-9, a.rbc_sg)
    ob["f_rbc"] = ob.bc_sp2 * 1e-12 / m_core / (ob.N_acc * 1e6)
    lb["f_rbc"] = lb.bc_sp2 * 1e-12 / m_core / (lb.N_acc * 1e6)
    ob["f_rbc_true"] = ob.f_rbc          # ATom has only the estimate; compare it with the library's true value
    ob["w"] = 1.0
    print(f"ATom: {len(ob)} one-minute samples at p > 650 hPa; library: {len(lb)} states")
    print(f"rBC estimate: lognormal cores, CMD {a.rbc_cmd:g} nm, sigma_g {a.rbc_sg:g}: mean core "
          f"mass 90-550 nm {m_core * 1e18:.2f} fg; library's own mean core mass, weighted "
          f"p25/p50/p75: " + " ".join(f"{v * 1e18:.2f}" for v in
                                     _wq(lb.m_core_mean.values, lb.w.values, (.25, .5, .75))) + " fg")
    for cmd in (90.0, 100.0, 120.0):
        mc = rbc_mean_core_mass(cmd * 1e-9, a.rbc_sg)
        f = ob.bc_sp2 * 1e-12 / mc / (ob.N_acc * 1e6)
        print(f"  ATom f_rbc with CMD {cmd:g} nm: p25/p50/p75 "
              + " ".join(f"{v:.2g}" for v in _wq(f.values, ob.w.values, (.25, .5, .75)))
              + f"; share < 1e-3: {np.nanmean(f[np.isfinite(f)] < 1e-3):.3f}")
    lr = lb[lb.f_rbc_true > 0]
    ratio = lr.f_rbc / lr.f_rbc_true
    print("library test of the rBC estimate (estimated / true f_rbc), p10/p50/p90: "
          + " ".join(f"{v:.2f}" for v in _wq(ratio.values, lr.w.values, (.1, .5, .9))))
    ob["kappa_nr_ams"] = ob.kappa_nr                       # ATom's AMS kappa uses organics 0.1
    cols = ["N_ait", "N_acc", "ccn01_acc", "ccn1_fine", "kappa_nr_ams", "org_frac_nr", "f_dust", "f_salt", "f_bb",
            "f_ec", "f_so", "bc_sp2", "f_rbc", "f_rbc_true", "dip"]
    for bname, plo, phi in BANDS:
        ib = (ob.pressure > plo) & (ob.pressure <= phi)
        lbb = lb[(lb.pressure > plo) & (lb.pressure <= phi)]
        lrem = lbb[lbb.regime.isin(REMOTE)]
        print(f"\n######## {bname}: ATom {ib.sum()} samples; library {len(lbb)} states "
              f"({len(lrem)} marine/polar/FT) ########")
        print("== quantiles p5 p25 p50 p75 p95 (number at STP, cm-3; BC ng m-3)")
        for c in cols:
            print(f"  {c:10s}")
            for lab, sub in [("ATom all", ob[ib])] + [
                    (f"ATom {n}", ob[ib & (ob.lat.abs() >= lo) & (ob.lat.abs() < hi)]) for n, lo, hi in LATS] + [
                    ("lib all", lbb), ("lib remote", lrem)]:
                q = _wq(sub[c].values.astype(float), sub.w.values)
                nn = np.isfinite(sub[c].values.astype(float)).sum()
                print(f"    {lab:14s} n={nn:6d} " + " ".join(f"{v:9.3g}" for v in q))
        # clean and bimodal tails
        print("== tails: share of samples (ATom) / of air mass (library) with")
        tails = [("f_rbc < 1e-3", lambda d: d.f_rbc < 1e-3, "f_rbc"),
                 ("true f_rbc < 1e-3", lambda d: d.f_rbc_true < 1e-3, "f_rbc_true"),
                 ("f_rbc < 1e-2", lambda d: d.f_rbc < 1e-2, "f_rbc"),
                 ("f_dust < 1e-3", lambda d: d.f_dust < 1e-3, "f_dust"),
                 ("f_dust > 0.05", lambda d: d.f_dust > 0.05, "f_dust"),
                 ("f_salt > 0.1", lambda d: d.f_salt > 0.1, "f_salt"),
                 ("f_bb > 0.2", lambda d: d.f_bb > 0.2, "f_bb"),
                 ("dip < 0.7", lambda d: d.dip < 0.7, "dip")]
        for lab, fn, c in tails:
            vals = []
            for sub in (ob[ib], lbb, lrem):
                ok = np.isfinite(sub[c].values.astype(float))
                vals.append((sub.w[ok] * fn(sub[ok])).sum() / max(sub.w[ok].sum(), 1e-30))
            print(f"  {lab:14s} ATom {vals[0]:.3f}  lib all {vals[1]:.3f}  lib remote {vals[2]:.3f}")
        # joint coverage
        ks = list(TOL)
        A = np.column_stack([_tx(k, ob.loc[ib, k].values.astype(float)) / TOL[k] for k in ks])
        B = np.column_stack([_tx(k, lbb[k].values.astype(float)) / TOL[k] for k in ks])
        A, B = A[np.isfinite(A).all(1)], B[np.isfinite(B).all(1)]
        if len(A) and len(B):
            tr = cKDTree(B)
            for rad in (1.0, 2.0):
                hit = np.array([len(x) > 0 for x in tr.query_ball_point(A, rad, p=np.inf)])
                print(f"== joint coverage ({', '.join(ks)}): ATom samples with a library state "
                      f"within {rad:g}x tolerance: {hit.mean():.3f} of {len(A)}")
            dist = tr.query(A, p=np.inf)[0]
            far = np.argsort(dist)[-5:]
            print("   most distant ATom samples (tolerance units): "
                  + "; ".join(f"{dist[i]:.1f}" for i in far))
            # which descriptor limits coverage: per-descriptor 1x hit rate of nearest neighbours
            nn = tr.query(A, p=np.inf)[1]
            over = np.abs(A - B[nn]) > 1
            print("   descriptors outside 1x at the nearest library state: "
                  + ", ".join(f"{k} {v:.2f}" for k, v in zip(ks, over.mean(0))))
    # median spectra
    print("\n== median dN/dlogD (cm-3) at selected diameters, by band")
    dmid = o["dmid"]
    pick = [np.argmin(np.abs(dmid - x * 1e-9)) for x in (15, 25, 40, 60, 90, 130, 200, 300, 500, 800)]
    print("  " + " " * 22 + " ".join(f"{dmid[i] * 1e9:7.0f}" for i in pick))
    for bname, plo, phi in BANDS:
        ib = ((ob.pressure > plo) & (ob.pressure <= phi)).values
        jb = ((lb.pressure > plo) & (lb.pressure <= phi)).values
        jr = jb & lb.regime.isin(REMOTE).values
        for lab, sp in [("ATom", np.nanmedian(o["dndlog"][ib], 0)),
                        ("lib all", np.median(L["dndlog"][jb], 0)),
                        ("lib remote", np.median(L["dndlog"][jr], 0))]:
            print(f"  {bname:10s} {lab:11s} " + " ".join(f"{sp[i]:7.1f}" for i in pick))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("atom")
    s.add_argument("atom")
    s.add_argument("--pmin", type=float, default=650.0, help="hPa")
    s.add_argument("--out", required=True)
    s = sp.add_parser("lib")
    s.add_argument("runs")
    s.add_argument("--atom", required=True, help="the reduced ATom file, for the diameter grid")
    s.add_argument("--enses", nargs="+", default=["301-316"])
    s.add_argument("--per-class", type=int, default=4000)
    s.add_argument("--files", default=None,
                   help="a list of state files to use instead of the ensembles (one regime)")
    s.add_argument("--regime", default="urban_plume", help="regime label for --files")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--jobs", type=int, default=64)
    s.add_argument("--out", required=True)
    s = sp.add_parser("compare")
    s.add_argument("atom")
    s.add_argument("lib")
    s.add_argument("--rbc-cmd", type=float, default=100.0,
                   help="nm, rBC count median diameter (published 90-120; Pallas 95-99, sigma 1.57)")
    s.add_argument("--rbc-sg", type=float, default=1.6)
    a = p.parse_args(argv)
    dict(atom=atom, lib=lib, compare=compare)[a.cmd](a)


if __name__ == "__main__":
    main()
