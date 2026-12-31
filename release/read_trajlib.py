"""Reader for PartMC-TrajLib v1.0 (HDF5). Needs numpy and h5py;
pandas (with pyarrow) for the index.

    from read_trajlib import load_index, read_state, iter_states
    idx = load_index(root)                    # one row per state, all files
    st = read_state(root, idx.iloc[0])        # one state
    for row, st in iter_states(f"{root}/trajlib_ens01_base.h5"):   # a whole file, in order
        ...

A state is a dict:
    names       aerosol species (20, the last is H2O)
    mass        (n_particles, 20) float32, kg of each species in each computational particle
    num_conc    (n_particles,) float32, m^-3: number concentration each particle represents
    gas_names   gas species (77)
    gas         (77,) float32, mixing ratios in ppb
    density, kappa, molec_weight   per aerosol species (kg m^-3, 1, kg mol^-1)
and `row` (from load_index) holds the state's class, environment, weight, split and diagnostics.

Number concentration of the population: num_conc.sum(); mass concentration of species j:
(num_conc * mass[:, j]).sum().
"""
import glob
import os

import h5py
import numpy as np

_SPECIES = {}


def _species(h):
    key = h.filename
    if key not in _SPECIES:
        sp = h["species"]
        _SPECIES[key] = dict(
            names=[s.decode() if isinstance(s, bytes) else s for s in sp["name"][:]],
            density=sp["density"][:], kappa=sp["kappa"][:], molec_weight=sp["molec_weight"][:],
            gas_names=[s.decode() if isinstance(s, bytes) else s for s in h["gas_species/name"][:]],
        )
    return _SPECIES[key]


def _table(path):
    import pandas as pd
    with h5py.File(path, "r") as h:
        cols = {}
        for c, d in h["states"].items():
            if c == "gas_mixing_ratio":
                continue
            v = d[:]
            cols[c] = v.astype(str) if v.dtype == object else v
    df = pd.DataFrame(cols)
    df.insert(0, "file", os.path.basename(path))
    df.insert(1, "row", np.arange(len(df)))
    return df


def load_index(root):
    """One row per state of the release: index.parquet if present, else built from the files."""
    import pandas as pd
    p = os.path.join(root, "index.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    files = sorted(glob.glob(os.path.join(root, "trajlib_ens*.h5")))
    return pd.concat([_table(f) for f in files], ignore_index=True)


def _state(h, i, start, n):
    st = dict(_species(h))
    st["mass"] = h["particles/mass"][start:start + n]
    st["num_conc"] = h["particles/num_conc"][start:start + n]
    st["gas"] = h["states/gas_mixing_ratio"][i]
    return st


def read_state(root, row):
    """The state of one index row (needs the columns file and row)."""
    with h5py.File(os.path.join(root, row["file"]), "r") as h:
        i = int(row["row"])
        return _state(h, i, int(h["states/particle_start"][i]), int(h["states/n_particles"][i]))


def iter_states(path, block=2_000_000):
    """Yield (i, state) for every state of one file, reading the particles in large blocks."""
    with h5py.File(path, "r") as h:
        start = h["states/particle_start"][:]
        count = h["states/n_particles"][:]
        gas = h["states/gas_mixing_ratio"][:]
        sp = _species(h)
        b0 = b1 = 0
        M = N = None
        for i in range(len(start)):
            a, n = int(start[i]), int(count[i])
            if M is None or a + n > b1:
                b0, b1 = a, max(a + n, a + block)
                M = h["particles/mass"][b0:b1]
                N = h["particles/num_conc"][b0:b1]
            st = dict(sp)
            st["mass"] = M[a - b0:a - b0 + n]
            st["num_conc"] = N[a - b0:a - b0 + n]
            st["gas"] = gas[i]
            yield i, st


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    idx = load_index(root)
    r = idx.iloc[0]
    st = read_state(root, r)
    print(f"{len(idx)} states; first: {r['state_id']}, {len(st['num_conc'])} particles, "
          f"N = {st['num_conc'].sum() / 1e6:.1f} cm^-3 (index N_tot {r['N_tot']:.1f})")
