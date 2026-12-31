"""Effect of the rounding of the particle masses in the release: file size, and the change per particle,
per species and in derived quantities (CCN, kappa, size, counts of BC and dust particles, ice nuclei).

  python experiments/rounding_test.py OUT [N_PARCELS] [LIBRARY]

LIBRARY holds index.parquet and the parcel archives (default: scenlib.paths.RUNS). The rows "release" are
the rounding that scenlib.release applies (16 bits of the mantissa); the others are alternatives. The
result is data/experiments/tests/rounding.txt."""
import os
import sys
import tarfile

import h5py
import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scenlib import paths  # noqa: E402

ROOT = sys.argv[3] if len(sys.argv) > 3 else paths.RUNS
OUT = sys.argv[1]
NPARC = int(sys.argv[2]) if len(sys.argv) > 2 else 60
DUST = ["OIN", "Ca", "CO3"]
A_KELVIN = 4 * 0.072 * 0.018 / (8.314 * 293.15 * 1000.0)   # m, water at 20 C


def bitround(x, keep):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).copy()
    drop = 23 - keep
    u += np.uint32(1 << (drop - 1))
    u &= np.uint32(~((1 << drop) - 1) & 0xFFFFFFFF)
    return u.view(np.float32)


idx = pd.read_parquet(f"{ROOT}/index.parquet")
key = ["ens", "variant", "pid", "seg"]
idx = idx[idx.k == idx.groupby(key).k.transform("max")]          # end of each segment
rng = np.random.default_rng(2)
tars = rng.choice(idx.tar.unique(), NPARC, replace=False)
sel = idx[idx.tar.isin(tars)]

states = []
for t in tars:
    want = set(sel[sel.tar == t].member)
    path = os.path.join(ROOT, t) if os.path.exists(os.path.join(ROOT, t)) else os.path.join(ROOT, t + ".gz")
    with tarfile.open(path) as tf:
        for m in tf:
            if m.name not in want:
                continue
            with netCDF4.Dataset("x", memory=tf.extractfile(m).read()) as d:
                v = d.variables
                names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
                mass = np.asarray(v["aero_particle_mass"][:], dtype=np.float64)
                if mass.shape[0] == len(names):
                    mass = mass.T
                n = np.asarray(v["aero_num_conc"][:], dtype=np.float64)
                rho = np.asarray(v["aero_density"][:], dtype=float)
                kap = np.asarray(v["aero_kappa"][:], dtype=float)
                gas = np.asarray(v["gas_mixing_ratio"][:])
            states.append((mass, n, gas))
nst = len(states)
print(f"{nst} end-of-segment states from {NPARC} parcels; mean particles "
      f"{np.mean([len(s[1]) for s in states]):.0f}")
iH2O = names.index("H2O")
dry = [i for i in range(len(names)) if i != iH2O]
idust = [names.index(s) for s in DUST]
iBC = names.index("BC")


def flush(M):
    return np.where(M < 1e-7 * M.sum(1, keepdims=True), 0.0, M)


def make(kind, M):
    if kind == "release":                # exactly what scenlib.release writes
        from scenlib.release import bitround as release_bitround
        return release_bitround(M)
    if "fl" in kind:
        M = flush(M)
    M = M.astype(np.float32)
    for k in (8, 10, 12, 14, 16):
        if f"b{k}" in kind:
            M = bitround(M, k)
    return M


# ---------------------------------------------------------------- sizes
M64 = np.concatenate([s[0] for s in states])
N = np.concatenate([s[1] for s in states]).astype(np.float32)
G = np.stack([s[2] for s in states]).astype(np.float32)
NSTATE_A = 462_000            # end-of-segment states in the whole library (0.487 of 948,778)
print("\nsizes (HDF5, gzip 6 + shuffle; num_conc and gas float32 unrounded in all)")
kinds = ["f32", "f32_fl", "f32_b16", "f32_b14", "f32_fl_b16", "f32_fl_b14", "f32_fl_b12", "f32_fl_b10",
         "f32_fl_b8"]
for kind in kinds:
    M = make(kind, M64)
    f = f"{OUT}/{kind}.h5"
    with h5py.File(f, "w") as h:
        kw = dict(compression="gzip", compression_opts=6, shuffle=True)
        h.create_dataset("mass", data=M, chunks=(min(65536, len(M)), M.shape[1]), **kw)
        h.create_dataset("num_conc", data=N, chunks=(min(65536, len(N)),), **kw)
        h.create_dataset("gas", data=G, **kw)
        szm = h["mass"].id.get_storage_size()
    sz = os.path.getsize(f)
    print(f"  {kind:12s} {sz / nst / 1e3:7.1f} kB/state (mass {szm / nst / 1e3:6.1f})  "
          f"option A = {sz / nst * NSTATE_A / 1e9:5.0f} GB")
    os.remove(f)

# ---------------------------------------------------------------- per entry, per species
F = flush(M64)
print("\nper particle and species, against the double-precision original")
print("  species  share of particles  share of those  max share of the  max relative error of a "
      "single entry")
print("           holding it          zeroed by flush species' mass in    float32  b16      b14      b12      b10")
print("                                               a state lost to flush")
R = {k: make(k, M64).astype(np.float64) for k in ["f32_fl", "f32_fl_b16", "f32_fl_b14", "f32_fl_b12", "f32_fl_b10"]}
bounds = np.cumsum([0] + [len(s[1]) for s in states])
for j, nm in enumerate(names):
    has = M64[:, j] > 0
    z = has & (F[:, j] == 0)
    lost = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        tot = (N[a:b] * M64[a:b, j]).sum()
        if tot > 0:
            lost.append((N[a:b] * (M64[a:b, j] - F[a:b, j])).sum() / tot)
    keepnz = F[:, j] > 0
    errs = [np.abs(R[k][keepnz, j] / F[keepnz, j] - 1).max() if keepnz.any() else 0.0 for k in R]
    print(f"  {nm:6s}   {has.mean():8.3f}            {z.sum() / max(has.sum(), 1):9.2e}      "
          f"{max(lost) if lost else 0:9.2e}         " + "  ".join(f"{e:.1e}" for e in errs))


# ---------------------------------------------------------------- derived quantities
def derived(M, n):
    M = np.asarray(M, dtype=np.float64)
    vol = M / rho[None, :]
    vd = vol[:, dry].sum(1)
    D = (6 * vd / np.pi) ** (1 / 3)
    kp = (vol[:, dry] * kap[dry][None, :]).sum(1) / np.maximum(vd, 1e-300)
    sc = np.sqrt(4 * A_KELVIN ** 3 / (27 * np.maximum(kp, 1e-6) * np.maximum(D, 1e-12) ** 3))
    vdu = vol[:, idust].sum(1)
    Ddu = (6 * vdu / np.pi) ** (1 / 3)
    out = dict(D=D, kappa=kp, sc=sc)
    pop = {}
    for s in (0.001, 0.003, 0.01):
        pop[f"CCN_{s * 100:g}%"] = n[sc <= s].sum()
    pop["N_dust>0"] = n[vdu > 0].sum()
    pop["N_BC>0"] = n[M[:, iBC] > 0].sum()
    for T in (-15, -25):            # Niemand et al. (2012) dust surface-site density
        ns = np.exp(-0.517 * T + 8.934)
        pop[f"INP_{T}C"] = (n * -np.expm1(-ns * np.pi * Ddu ** 2)).sum()
    pop["PM1"] = (n * M[:, dry].sum(1))[D < 1e-6].sum()
    pop["kappa_mean>50nm"] = np.average(kp[D > 5e-8], weights=n[D > 5e-8]) if (D > 5e-8).any() else np.nan
    pop["dust_mass"] = (n * M[:, idust].sum(1)).sum()
    return out, pop


print("\nderived quantities: max over particles of |relative change| (particles with that quantity > 0)")
base = [derived(M64[a:b], N[a:b].astype(np.float64)) for a, b in zip(bounds[:-1], bounds[1:])]
for kind in ["release", "f32", "f32_b16", "f32_fl", "f32_fl_b16", "f32_fl_b14", "f32_fl_b12", "f32_fl_b10"]:
    Mk = make(kind, M64)
    pmax = {q: 0.0 for q in ("D", "kappa", "sc")}
    popmax = {}
    flips = 0
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        o, p = derived(Mk[a:b], N[a:b].astype(np.float64))
        o0, p0 = base[i]
        for q in pmax:
            ok = o0[q] > 0
            pmax[q] = max(pmax[q], np.abs(o[q][ok] / o0[q][ok] - 1).max())
        for q in p:
            if p0[q] > 0:
                popmax[q] = max(popmax.get(q, 0.0), abs(p[q] / p0[q] - 1))
        flips += int(((o["sc"] <= 0.003) != (o0["sc"] <= 0.003)).sum())
    print(f"  {kind:12s} particle: " + "  ".join(f"{q} {pmax[q]:.1e}" for q in pmax)
          + f"   particles changing CCN(0.3%) class: {flips} of {len(Mk)}")
    print(f"  {'':12s} state:    " + "  ".join(f"{q} {popmax[q]:.1e}" for q in popmax))
