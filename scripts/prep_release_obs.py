"""The quantities of the comparison with observations, for every state of the release.

    python scripts/prep_release_obs.py OUT.npz [--jobs 120]        # one CPU node

For each state it calls scenlib.obs_atom.lib_quantities (and keeps a few gas mixing ratios), the function that made the sampled
library file lib_atom.npz, on the particles as they are stored in the release. The release
does not store particle sources, so the two single-particle types that need them (biomass
burning and ship exhaust) are not computed; dust and sea salt, which the coverage test uses,
depend on composition only.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scenlib import paths  # noqa: E402
from scenlib.obs_atom import lib_quantities  # noqa: E402

REL = paths.RELEASE
ATOM = os.path.join(paths.OBS, "atom.npz")
CHUNK = 200
GASES = ["CO", "O3", "NO", "NO2", "HNO3", "SO2", "NH3", "ISOP"]   # ppb, for the joint test
DMID = np.load(ATOM)["dmid"]


def work(task):
    fname, r0, r1 = task
    out = []
    with h5py.File(os.path.join(REL, fname), "r") as f:
        start = f["states/particle_start"][r0:r1]
        npart = f["states/n_particles"][r0:r1]
        T = f["states/temperature"][r0:r1]
        P = f["states/pressure"][r0:r1]
        names = [x.decode() for x in f["species/name"][:]]
        gnames = [x.decode().strip() for x in f["gas_species/name"][:]]
        gas = f["states/gas_mixing_ratio"][r0:r1][:, [gnames.index(g) for g in GASES]]
        rho, kap = f["species/density"][:], f["species/kappa"][:]
        s0, s1 = int(start[0]), int(start[-1] + npart[-1])
        mass = f["particles/mass"][s0:s1].astype(float)
        num = f["particles/num_conc"][s0:s1].astype(float)
    for i in range(r1 - r0):
        a, b = int(start[i]) - s0, int(start[i] + npart[i]) - s0
        n = b - a
        r, _ = lib_quantities(mass[a:b], num[a:b], rho, kap, names, float(T[i]), float(P[i]), ["none"],
                              np.arange(n), np.ones(n, int), np.zeros(n, int), DMID)
        r["file"], r["row"] = fname, r0 + i
        for j, g in enumerate(GASES):
            r[g] = float(gas[i, j])
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=120)
    p.add_argument("--limit", type=int, default=0, help="states per file, for a test")
    a = p.parse_args()
    idx = pd.read_parquet(os.path.join(REL, "index.parquet"),
                          columns=["file", "row", "state_id", "variant", "regime", "ens", "split", "w_airmass",
                                   "depth", "sibling_of", "relative_humidity", "latitude",
                                   "elapsed_time", "seg"])
    tasks = []
    for fname, n in idx.groupby("file").row.max().items():
        n = min(n + 1, a.limit) if a.limit else n + 1
        tasks += [(fname, r, min(r + CHUNK, n)) for r in range(0, n, CHUNK)]
    tasks.sort(key=lambda t: (t[1], t[0]))                 # spread the files over the workers
    with Pool(a.jobs) as pool:
        res = [r for chunk in pool.imap_unordered(work, tasks) for r in chunk]
    q = pd.DataFrame(res)
    d = idx.merge(q, on=["file", "row"], how="inner")
    cols = {}
    for c in d.columns:
        v = d[c].to_numpy()
        cols[c] = v.astype(str) if v.dtype == object else v.astype(np.float32) if v.dtype.kind == "f" else v
    cols["h5file"] = cols.pop("file")
    np.savez_compressed(a.out, **cols)
    print(f"wrote {a.out}: {len(d)} states, {len(cols)} columns")


if __name__ == "__main__":
    main()
