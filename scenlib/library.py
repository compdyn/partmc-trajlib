"""Read states of the scenario library (see scenlib.export for the index columns).

    import pandas as pd
    from scenlib.library import read_state, read_parcel
    idx = pd.read_parquet(f"{root}/index.parquet")
    st = read_state(root, idx.iloc[0])                 # one state
    for row, st in read_parcel(root, idx[idx.tar == idx.tar.iloc[0]]):   # a parcel at a time
        ...

A state is a dict: names (species), mass (n_particles, n_species) kg, num_conc (n_particles,)
m^-3, and temperature, relative_humidity, pressure. A parcel archive is pNNNNN.tar, or
pNNNNN.tar.gz in a compressed copy; both are accepted. Reading a whole parcel at once
(read_parcel) decompresses its archive once.
"""
import os
import tarfile

import numpy as np


def _archive(root, tar):
    for p in (os.path.join(root, tar + ".gz"), os.path.join(root, tar)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(os.path.join(root, tar) + "[.gz]")


def _decode(name, buf, species=None):
    import netCDF4
    with netCDF4.Dataset(os.path.basename(name), memory=buf) as d:
        v = d.variables
        names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
        mass = np.asarray(v["aero_particle_mass"][:], dtype=float)
        if mass.ndim == 2 and mass.shape[0] == len(names) and mass.shape[1] != len(names):
            mass = mass.T
        st = dict(names=names, mass=mass,
                  num_conc=np.asarray(v["aero_num_conc"][:], dtype=float))
        for k in ("temperature", "relative_humidity", "pressure"):
            if k in v:
                st[k] = float(v[k][...])
    if species is not None:
        st["mass"] = st["mass"][:, [names.index(s) for s in species]]
        st["names"] = list(species)
    return st


def read_state(root, row, species=None):
    with tarfile.open(_archive(root, row["tar"])) as t:
        return _decode(row["member"], t.extractfile(row["member"]).read(), species)


def read_parcel(root, rows, species=None):
    """Yield (row, state) for the given index rows of ONE parcel archive, in archive order."""
    tars = set(rows["tar"])
    if len(tars) != 1:
        raise ValueError("rows of more than one parcel archive")
    want = {m: r for m, (_, r) in zip(rows["member"], rows.iterrows())}
    with tarfile.open(_archive(root, tars.pop()), mode="r|*") as t:
        for m in t:
            if m.name in want:
                yield want[m.name], _decode(m.name, t.extractfile(m).read(), species)
