"""Populations of the global MPAS-PartMC simulation, pooled to the size of the library states.

  python -m scenlib.mpas_ref OUT.csv SEG_DIR [SEG_DIR ...] [--zmax 3000] [--jobs N]
         [--oc-kappa K --alt-out ALT.csv]

Reads the particle snapshot at the end of each segment of the simulation
(SEG_DIR/pmc_out/particles_s<step>_r<task>.nc, one file per MPI task) and the restart file at that
time (SEG_DIR/restart.*.nc). Pools the particles of the snapshot into populations large enough
(>= POOL_MIN = 1000 computational particles; a box holds only about 23) for the per-state
descriptors of scenlib.diagnostics (describe_arrays), and writes one CSV row per pool. Pooling,
per snapshot and model layer (layer index; the terrain-following layers keep nearly the same
height above ground across cells), separately for each surface class (land: landmask 1; sea ice:
ocean with seaice >= 0.5; ocean: the rest), so that a pool does not mix land and ocean air:
- weighted k-means (weights: computational particles per box) of the cells' unit vectors into
  round(particles / POOL_TARGET) pools, so pools are compact and of similar particle count;
- cells farther than R_DETACH_KM from their k-means centre (isolated islands, small ice or land
  fragments) are detached into their own pools;
- pools below POOL_MIN particles are merged, smallest first, into the nearest pool (centroid
  distance) of the same class within R_SAME_KM, else into the nearest pool of any class (the
  pool then records its land and sea-ice air-mass shares).
At the 120 km mesh (40962 cells), a pool is about 45-75 cells, about 800-1000 km across (columns
r_rms_km, r_max_km). Layers present in fewer than MIN_LEVEL_SHARE of the cells (centres <= zmax
only over some terrain) are dropped. The pooled population is the air-mass-weighted mean of its
boxes: each particle's part_num_conc is multiplied by air_mass_box / air_mass_pool, so pooled
concentrations are sum_b c_b M_b / sum_b M_b (equal to the volume-weighted mean where the air
density is uniform across the pool). Species densities and kappas are those of the run's
aero_data (DENSITY, KAPPA below); --oc-kappa K --alt-out ALT.csv also writes
the descriptors with kappa(OC) = K (the library's aero_data has 0.001, the run 0.1). Particle
age (age_mean_h) is from part_create_time, i.e. of the particle's FIRST component, not the oldest
as for the library.

Conventions:
- part_num_conc (m-3) is the number concentration represented by one computational particle.
  It already contains the run's weighting (power-of-two weight levels, number-mass bridge
  weights at emission, weight-window thinning), so a box's concentration of anything is the
  plain sum over its particles of part_num_conc * (per-particle quantity). Summed masses equal
  the box's mass_conc field to float32 round-off.
- Concentrations are per m3 of ambient air (not STP).
- Height above ground: from zgrid (m above sea level, nCells x nVertLevels+1) of the run's
  restart file: layer k spans zgrid[k-1]..zgrid[k], minus the terrain zgrid[0]. The snapshot's
  `height` (cell centre) equals the zgrid centre to 1 mm.
- Air mass of a box: dry_air_density * volume from the snapshot (both the run's own fields;
  volume = areaCell * layer depth exactly). Dry air only (water vapour excluded).
- Land/ocean (landmask), sea ice fraction and PBL height (hpbl) come from the restart file at
  the snapshot time (the snapshot is stamped one time step, 12 min, before the restart time).
- Dry diameter: volume-equivalent, from the dry species masses and the densities of the
  simulation's aero_data (DENSITY below).
"""
import argparse
import glob
import multiprocessing as mp
import os
import re
from datetime import datetime, timedelta

import numpy as np

# density (kg m-3) of the aero_data of the simulation
DENSITY = {"SO4": 1800, "NO3": 1800, "Cl": 2200, "NH4": 1800, "MSA": 1800, "ARO1": 1400,
           "ARO2": 1400, "ALK1": 1400, "OLE1": 1400, "API1": 1400, "API2": 1400, "LIM1": 1400,
           "LIM2": 1400, "CO3": 2600, "Na": 2200, "Ca": 2600, "OIN": 2600, "OC": 1000,
           "BC": 1800, "H2O": 1000}
# kappa of the aero_data of the simulation
KAPPA = {"SO4": 0.65, "NO3": 0.65, "Cl": 1.28, "NH4": 0.65, "MSA": 0.53, "ARO1": 0.1, "ARO2": 0.1,
         "ALK1": 0.1, "OLE1": 0.1, "API1": 0.1, "API2": 0.1, "LIM1": 0.1, "LIM2": 0.1, "CO3": 0.53,
         "Na": 1.28, "Ca": 0.53, "OIN": 0.1, "OC": 0.1, "BC": 0.0, "H2O": 0.0}
R_EARTH_KM = 6371.0
T2000 = datetime(2000, 1, 1)
G = {}          # restart fields, shared with the worker processes (fork)


def snapshot_files(seg_dir):
    """Particle files of the last output step in seg_dir/pmc_out; checks completeness."""
    files = glob.glob(os.path.join(seg_dir, "pmc_out", "particles_s*_r*.nc"))
    steps = sorted({int(re.search(r"_s(\d+)_r", f).group(1)) for f in files})
    if not steps:
        raise FileNotFoundError(f"no particle files in {seg_dir}/pmc_out")
    step = steps[-1]
    files = sorted(f for f in files if f"_s{step:08d}_r" in f)
    ranks = sorted(int(re.search(r"_r(\d+)\.nc", f).group(1)) for f in files)
    if ranks != list(range(len(ranks))):
        raise RuntimeError(f"{seg_dir}: step {step} has ranks missing ({len(ranks)} files)")
    return step, files


def restart_for(seg_dir, t_snap):
    """The restart file of seg_dir nearest the snapshot time (within 1 h), else None."""
    best = None
    for f in glob.glob(os.path.join(seg_dir, "restart.*.nc")):
        m = re.search(r"restart\.(\d{4}-\d\d-\d\d_\d\d)\.00\.00\.nc", f)
        if not m:
            continue
        dt = abs((datetime.strptime(m.group(1), "%Y-%m-%d_%H") - t_snap).total_seconds())
        if dt <= 3600 and os.path.exists(f) and (best is None or dt < best[0]):
            best = (dt, f)
    return best[1] if best else None


def load_restart(path):
    import netCDF4
    with netCDF4.Dataset(path) as r:
        out = {"zgrid": np.asarray(r["zgrid"][:], dtype=float),
               "latCell": np.asarray(r["latCell"][:], dtype=float),
               "lonCell": np.asarray(r["lonCell"][:], dtype=float),
               "landmask": np.asarray(r["landmask"][:]).astype(int)}
        for v in ("hpbl", "seaice", "xland"):
            out[v] = np.asarray(r[v][0, :], dtype=float) if v in r.variables else None
    return out


POOL_MIN = 1000          # computational particles per pool, at least
POOL_TARGET = 1300       # k-means: number of pools = particles / POOL_TARGET
R_DETACH_KM = 1000.0     # cells farther than this from their k-means centre get their own pool
R_SAME_KM = 1500.0       # a small pool merges into the nearest same-class pool if this near
MIN_LEVEL_SHARE = 0.1    # drop layers present in fewer than this share of the cells
SURF = ("ocean", "land", "seaice")
POOL_HEADER = """\
# MPAS-PartMC simulation: pooled populations (snapshot x model layer x ~50 neighbouring cells of
# one surface class), made by scenlib/mpas_ref.py (see its docstring for the pooling).
# Metadata: lat_deg/lon_deg pool centroid (air-mass weighted); r_rms_km/r_max_km air-mass RMS and
#   maximum great-circle distance of the pool's cells from the centroid; surface: class of the
#   pool's k-means seed (ocean, land, seaice = ocean with seaice >= 0.5); land_frac/seaice_frac:
#   air-mass shares of land and sea-ice boxes; pbl_frac: air-mass share of boxes with the layer
#   centre below hpbl; z_mid_agl_m, hpbl_m air-mass means; air_mass_kg: dry air in the pool.
# Descriptors (from temperature on): scenlib.diagnostics.describe_arrays of the pooled particles,
#   part_num_conc scaled by air_mass_box / air_mass_pool (air-mass-weighted mean concentrations);
#   temperature, pressure, relative_humidity (water, from qv) and height (= z_mid_agl_m) are
#   air-mass means. Units as describe: N_* cm-3, M_*/PM* ug m-3 (ambient air), Dg_num m.
#   age_mean_h from part_create_time (first component, not the oldest one).
"""


def read_boxes(path):
    """(species names, box arrays, particle arrays) of the boxes of one particle file whose layer
    centre is at most G["zmax"] m above ground."""
    import netCDF4
    with netCDF4.Dataset(path) as d:
        names = d.species.split(",")
        cid = np.asarray(d["cell_id"][:])
        lev = np.asarray(d["level"][:])
        zg = G["zgrid"]
        zmid = 0.5 * (zg[cid - 1, lev - 1] + zg[cid - 1, lev]) - zg[cid - 1, 0]
        keep = np.flatnonzero(zmid <= G["zmax"])
        if keep.size == 0:
            return None
        npart = np.asarray(d["n_part"][:])[keep].astype(np.int64)
        start = np.asarray(d["part_start"][:])[keep].astype(np.int64)
        b = {"cell_id": cid[keep], "level": lev[keep], "z_mid_agl_m": zmid[keep], "n_part": npart}
        for v in ("volume", "temperature", "pressure", "qv", "dry_air_density"):
            b[v] = np.asarray(d[v][:], dtype=float)[keep]
        b["mass_conc"] = np.asarray(d["mass_conc"][:], dtype=float)[keep]
        sel = npart > 0
        pidx = (np.concatenate([np.arange(s, s + n) for s, n in zip(start[sel], npart[sel])])
                if sel.any() else np.zeros(0, dtype=np.int64))
        p = {"mass": np.asarray(d["part_mass"][:])[pidx],
             "w": np.asarray(d["part_num_conc"][:], dtype=float)[pidx],
             "ctime": np.asarray(d["part_create_time"][:], dtype=float)[pidx],
             "ncomp": np.asarray(d["part_n_comp"][:]).astype(np.int32)[pidx]}
    return names, b, p


def _unit(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def _gc_km(a, b):
    """Great-circle distance (km) between unit vectors a and b (broadcast)."""
    chord = np.linalg.norm(a - b, axis=-1)
    return 2 * R_EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1))


def _centres(xyz, lab, w, k):
    v = np.stack([np.bincount(lab, weights=w * xyz[:, j], minlength=k) for j in range(3)], axis=1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)


def assign_pools(xyz, npart, surf):
    """Pool labels (0..K-1) for the cells of one layer: unit vectors xyz, computational particles
    npart, surface class surf. See the module docstring."""
    from sklearn.cluster import KMeans
    lab = np.full(len(xyz), -1)
    cls = []
    k0 = 0
    wt = npart + 0.1
    for c in np.unique(surf):
        sel = np.flatnonzero(surf == c)
        k = int(min(len(sel), max(1, round(npart[sel].sum() / POOL_TARGET))))
        if k > 1:
            l = KMeans(n_clusters=k, n_init=1, random_state=0).fit(
                xyz[sel], sample_weight=wt[sel]).labels_.copy()
        else:
            l = np.zeros(len(sel), dtype=int)
        cen = _centres(xyz[sel], l, wt[sel], k)
        far = np.flatnonzero(_gc_km(xyz[sel], cen[l]) > R_DETACH_KM)
        l[far] = k + np.arange(far.size)
        _, l = np.unique(l, return_inverse=True)
        lab[sel] = l + k0
        cls += [c] * (l.max() + 1)
        k0 += l.max() + 1
    cls = np.array(cls)
    cnt = np.bincount(lab, weights=npart, minlength=k0)
    vec = np.stack([np.bincount(lab, weights=wt * xyz[:, j], minlength=k0) for j in range(3)], 1)
    alive = np.ones(k0, bool)
    target = np.arange(k0)
    while True:
        small = np.flatnonzero(alive & (cnt < POOL_MIN))
        if small.size == 0 or alive.sum() == 1:
            break
        i = small[np.argmin(cnt[small])]
        cen = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        d = _gc_km(cen[i][None, :], cen)
        d[~alive] = np.inf
        d[i] = np.inf
        same = np.where(cls == cls[i], d, np.inf)
        j = np.argmin(same) if same.min() <= R_SAME_KM else np.argmin(d)
        cnt[j] += cnt[i]
        vec[j] += vec[i]
        alive[i] = False
        target[i] = j
    for _ in range(k0):
        nxt = target[target]
        if np.array_equal(nxt, target):
            break
        target = nxt
    _, out = np.unique(target[lab], return_inverse=True)
    return out


def _rel_hum(T, p, qv):
    """Relative humidity over water from the vapour mixing ratio qv (kg/kg dry air); saturation
    vapour pressure as PartMC's env_state_sat_vapor_pressure."""
    e = qv / (qv + 0.622) * p
    return e / (611.2 * 10 ** (7.45 * (T - 273.15) / (T - 38.0)))


def _describe_pool(i):
    from .diagnostics import describe_arrays
    s, e = G["bounds"][i], G["bounds"][i + 1]
    out = []
    for kap in G["kappas"]:
        row = {k: float(G["env"][k][i]) for k in ("temperature", "relative_humidity", "pressure",
                                                   "height")}
        out.append(describe_arrays(G["P_mass"][s:e], G["P_n"][s:e], G["rho"], kap, G["names"],
                                   row=row, age=G["P_age"][s:e], n_comp=G["P_ncomp"][s:e]))
    return out


def pooled(out_csv, seg_dirs, zmax=3000.0, jobs=32, oc_kappa=None, alt_out=None, max_files=None):
    import netCDF4
    import pandas as pd
    frames = [[], []]
    for seg in seg_dirs:
        snap = os.path.basename(os.path.normpath(seg))
        step, files = snapshot_files(seg)
        with netCDF4.Dataset(files[0]) as d:
            t_now = float(d.time_since_2000_s)
        t_snap = T2000 + timedelta(seconds=t_now)
        rst = restart_for(seg, t_snap)
        if rst is None:
            raise FileNotFoundError(f"{seg}: no restart at the snapshot time (sea ice, hpbl)")
        G.update(load_restart(rst))
        G["zmax"] = zmax
        if max_files:
            files = files[:max_files]
        with mp.get_context("fork").Pool(jobs) as p:
            parts = [r for r in p.map(read_boxes, files, chunksize=2) if r is not None]
        names = parts[0][0]
        B = {k: np.concatenate([r[1][k] for r in parts]) for k in parts[0][1]}
        P = {k: np.concatenate([r[2][k] for r in parts]) for k in parts[0][2]}
        del parts
        nb = len(B["n_part"])
        pbox = np.repeat(np.arange(nb), B["n_part"])
        # check: particle sums reproduce the boxes' mass_conc
        msum = np.stack([np.bincount(pbox, weights=P["w"] * P["mass"][:, j], minlength=nb)
                         for j in range(len(names))], axis=1)
        tot = B["mass_conc"].sum(axis=1)
        relerr = np.abs(msum.sum(axis=1) - tot) / np.maximum(tot, 1e-30)
        c = B["cell_id"] - 1
        lat, lon = G["latCell"][c], G["lonCell"][c]
        xyz = _unit(lat, lon)
        am = B["dry_air_density"] * B["volume"]
        land = G["landmask"][c] == 1
        ice = (G["seaice"][c] >= 0.5) & ~land
        surf = np.where(land, 1, np.where(ice, 2, 0))
        ncell = len(np.unique(B["cell_id"]))
        box_pool = np.full(nb, -1)
        npool = 0
        dropped = []
        for L in np.unique(B["level"]):
            sel = np.flatnonzero(B["level"] == L)
            if sel.size < MIN_LEVEL_SHARE * ncell:
                dropped.append((int(L), sel.size))
                continue
            box_pool[sel] = assign_pools(xyz[sel], B["n_part"][sel], surf[sel]) + npool
            npool = box_pool.max() + 1
        ok = box_pool >= 0
        bp = box_pool[ok]
        a = am[ok]
        M = np.bincount(bp, weights=a, minlength=npool)

        def wmean(x):
            return np.bincount(bp, weights=a * x[ok], minlength=npool) / M

        cen = _centres(xyz[ok], bp, a, npool)
        dist = _gc_km(xyz[ok], cen[bp])
        rmax = np.zeros(npool)
        np.maximum.at(rmax, bp, dist)
        lev_pool = np.zeros(npool, dtype=int)
        lev_pool[bp] = B["level"][ok]
        # surface class of the pool: the class holding most of its particles
        sc = np.stack([np.bincount(bp, weights=B["n_part"][ok] * (surf[ok] == s), minlength=npool)
                       for s in range(3)], axis=1)
        seed = sc.argmax(axis=1)
        zmid = B["z_mid_agl_m"]
        hpbl = G["hpbl"][c] if G.get("hpbl") is not None else np.full(nb, np.nan)
        meta = pd.DataFrame({
            "snapshot": snap, "time_utc": t_snap.strftime("%Y-%m-%d_%H:%M"),
            "level": lev_pool, "pool": np.arange(npool),
            "n_cells": np.bincount(bp, minlength=npool),
            "lat_deg": np.degrees(np.arcsin(np.clip(cen[:, 2], -1, 1))),
            "lon_deg": np.degrees(np.arctan2(cen[:, 1], cen[:, 0])),
            "r_rms_km": np.sqrt(np.bincount(bp, weights=a * dist ** 2, minlength=npool) / M),
            "r_max_km": rmax, "surface": np.array(SURF)[seed],
            "land_frac": wmean(land.astype(float)), "seaice_frac": wmean(ice.astype(float)),
            "pbl_frac": wmean((zmid < hpbl).astype(float)), "z_mid_agl_m": wmean(zmid),
            "hpbl_m": wmean(hpbl), "air_mass_kg": M})
        G["env"] = {"temperature": wmean(B["temperature"]), "pressure": wmean(B["pressure"]),
                    "relative_humidity": wmean(_rel_hum(B["temperature"], B["pressure"], B["qv"])),
                    "height": wmean(zmid)}
        # pooled particles: part_num_conc scaled by the box's share of the pool's air mass
        ppool = box_pool[pbox]
        f = np.where(box_pool >= 0, am / M[np.maximum(box_pool, 0)], 0.0)
        kp = np.flatnonzero(ppool >= 0)
        order = kp[np.argsort(ppool[kp], kind="stable")]
        G["bounds"] = np.searchsorted(ppool[order], np.arange(npool + 1))
        G["P_mass"] = P["mass"][order]
        G["P_n"] = P["w"][order] * f[pbox[order]]
        G["P_age"] = t_now - P["ctime"][order]
        G["P_ncomp"] = P["ncomp"][order]
        del P
        G["names"] = names
        G["rho"] = np.array([DENSITY[s] for s in names], dtype=float)
        kap = np.array([KAPPA[s] for s in names], dtype=float)
        G["kappas"] = [kap]
        if oc_kappa is not None:
            k2 = kap.copy()
            k2[names.index("OC")] = oc_kappa
            G["kappas"].append(k2)
        with mp.get_context("fork").Pool(jobs) as p:
            res = p.map(_describe_pool, range(npool), chunksize=8)
        for j in range(len(G["kappas"])):
            frames[j].append(pd.concat([meta, pd.DataFrame([r[j] for r in res])], axis=1))
        npp = np.diff(G["bounds"])
        print(f"{snap}: t = {t_snap:%Y-%m-%d %H:%M} UTC, restart {os.path.basename(rst)}, {len(files)} "
              f"files, {nb} boxes in {ncell} cells, {len(pbox)} particles; mass_conc check: max rel "
              f"err {relerr.max():.2e}; dropped layers (level, boxes) {dropped}, "
              f"{(~ok).sum()} boxes, {B['n_part'][~ok].sum()} particles", flush=True)
        print(f"  {npool} pools; particles per pool min {npp.min()} p5 {np.percentile(npp, 5):.0f} "
              f"median {np.median(npp):.0f} p95 {np.percentile(npp, 95):.0f} max {npp.max()}; cells "
              f"per pool median {np.median(meta['n_cells']):.0f} (p5-p95 "
              f"{np.percentile(meta['n_cells'], 5):.0f}-{np.percentile(meta['n_cells'], 95):.0f}); "
              f"r_rms km median {meta['r_rms_km'].median():.0f} p95 "
              f"{meta['r_rms_km'].quantile(0.95):.0f}; r_max km median {meta['r_max_km'].median():.0f} "
              f"p95 {meta['r_max_km'].quantile(0.95):.0f} max {meta['r_max_km'].max():.0f}; "
              f"mixed-surface pools (land_frac in 0.05-0.95) {((meta['land_frac'] > 0.05) & (meta['land_frac'] < 0.95)).mean():.3f}",
              flush=True)
    for j, path in enumerate([out_csv] + ([alt_out] if oc_kappa is not None else [])):
        df = pd.concat(frames[j], ignore_index=True)
        with open(path, "w") as fh:
            fh.write(POOL_HEADER)
            if j == 1:
                fh.write(f"# kappa(OC) = {oc_kappa:g} instead of the run's {KAPPA['OC']:g}\n")
            df.to_csv(fh, index=False, float_format="%.6g")
        print(f"wrote {path}: {len(df)} pools, {df.shape[1]} columns")


def main(argv=None):
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("out_csv")
    q.add_argument("seg_dirs", nargs="+")
    q.add_argument("--zmax", type=float, default=3000.0, help="keep layers with centre <= zmax m agl")
    q.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    q.add_argument("--max-files", type=int, default=None, help="test: first N files per snapshot")
    q.add_argument("--oc-kappa", type=float, default=None, help="also: descriptors with this kappa(OC)")
    q.add_argument("--alt-out", default=None, help="CSV for the --oc-kappa descriptors")
    a = q.parse_args(argv)
    if (a.oc_kappa is None) != (a.alt_out is None):
        q.error("--oc-kappa and --alt-out go together")
    pooled(a.out_csv, a.seg_dirs, a.zmax, a.jobs, a.oc_kappa, a.alt_out, a.max_files)


if __name__ == "__main__":
    main()
