"""Write the public release of the library, PartMC-TrajLib: the end-of-segment states, as HDF5.

  python -m scenlib.release build LIB_ROOT OUT [--jobs 48] [--only ENS_VARIANT ...] [--max-tars N]
  python -m scenlib.release index OUT
  python -m scenlib.release verify LIB_ROOT OUT [--n 300]

What is released: of each segment, the last output state (the end of the segment, the state a
parcel carries into its next segment). Within a segment the states are strongly correlated;
keeping only the last halves the size and keeps every parcel and every segment.

A sibling state is released only where it differs from its base state. A replay has the inputs and
the random seed of its base parcel, so a parcel without emissions reproduces its base states
exactly. A sibling state is dropped if its particle masses, number concentrations and gas mixing
ratios, as written to the release, are all bit-identical to those of its base state.

What each state keeps: per particle the 20 species masses and the number concentration; per
state the 77 gas mixing ratios, the environment, and the index row (class, weight, split,
diagnostics). Inputs, logs and the PartMC bookkeeping (ids, sources, creation times, weights,
ice fields) are not released; they stay in the full library.

Precision: masses are rounded to 16 significant bits (relative error at most 2^-17 = 7.6e-6 of
each value, for every species on every particle) and stored as float32; values below the
float32 range (< 1.4e-45 kg, far below one molecule) become zero. Number concentrations and gas
mixing ratios are float32, not rounded further (gas values below 1.2e-38 ppb, such as O1D at
night, become zero). Rounding to nearest, ties to even, as in
Kloewer et al. (2021, Nat. Comput. Sci.).

The run ensembles have the numbers 301 to 316, which also set their random seeds. The release
numbers them 1 to 16 (run number minus ENS_OFFSET), in the file names and in the columns ens, state_id and sibling_of.

One HDF5 file per ensemble and variant, OUT/trajlib_ens01_base.h5 etc.:

  /species/name, density, molec_weight, kappa, num_ions     (20 aerosol species)
  /gas_species/name                                          (77 gases)
  /states/<column>          one row per state: the index columns (state_id, ens, variant, pid,
                            seg, k, sibling_of, regime, ..., diagnostics), the environment
                            (latitude, start_day_of_year, start_time_of_day,
                            segment_time, solar_zenith_angle), and particle_start, n_particles
  /states/gas_mixing_ratio  (n_states, 77) float32, ppb
  /particles/mass           (n_particles_total, 20) float32, kg per particle
  /particles/num_conc       (n_particles_total,) float32, m^-3

State i's particles are rows particle_start[i] : particle_start[i] + n_particles[i].
"""
import argparse
import glob
import os
import sys
import tarfile
import time
from multiprocessing import Pool

import h5py
import netCDF4
import numpy as np
import pandas as pd

KEEP_BITS = 16
PREFIX = "trajlib"   # file names PREFIX_ensNN_VARIANT.h5
ENS_OFFSET = 300     # the run ensembles 301-316 are the ensembles 1-16 of the release
NAME = "PartMC-TrajLib"
VERSION = "1.0"
TITLE = (f"{NAME} v{VERSION}: a library of particle-resolved aerosol populations for the global "
         "lower troposphere")
ENV = {  # name in the release: (variable in the state file, dtype)
    "latitude": ("latitude", "f8"),
    "start_day_of_year": ("start_day_of_year", "i4"),
    "start_time_of_day": ("start_time_of_day", "f8"),
    "segment_time": ("time", "f8"),
    "solar_zenith_angle": ("solar_zenith_angle", "f8"),
}
DROP_COLS = ["tar", "member", "n_part"]   # n_part is n_particles
CHUNK = 32768
SPECIES_VARS = [("density", "aero_density"), ("molec_weight", "aero_molec_weight"),
                ("kappa", "aero_kappa"), ("num_ions", "aero_num_ions")]


def bitround(x, keep=KEEP_BITS):
    """Round float64 values to `keep` mantissa bits (nearest, ties to even); return float32."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    u = x.view(np.uint64).copy()
    drop = 52 - keep
    half = np.uint64(1 << (drop - 1))
    u += half - np.uint64(1) + ((u >> np.uint64(drop)) & np.uint64(1))
    u &= ~np.uint64((1 << drop) - 1)
    return u.view(np.float64).astype(np.float32)


def end_states(idx):
    """Rows of the library index that are the last output of their segment."""
    key = ["ens", "variant", "pid", "seg"]
    return idx[idx.k == idx.groupby(key).k.transform("max")]


def group_name(ens, variant):
    return f"ens{ens:02d}_{variant}"


def _renum_id(sid):
    if not isinstance(sid, str) or not sid:
        return sid
    e, rest = sid.split("_", 1)
    return f"{int(e) - ENS_OFFSET}_{rest}"


def renumber(idx):
    """The library index with the release's ensemble numbers (ens, state_id, sibling_of)."""
    idx = idx.copy()
    idx["ens"] = idx.ens - ENS_OFFSET
    assert (idx.ens >= 1).all(), "ensemble numbers below ENS_OFFSET + 1"
    for c in ("state_id", "sibling_of"):
        idx[c] = idx[c].map(_renum_id)
    return idx


def _read_nc(data):
    with netCDF4.Dataset("x", memory=data) as d:
        v = d.variables
        names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
        mass = np.asarray(v["aero_particle_mass"][:], dtype=np.float64)
        if v["aero_particle_mass"].dimensions[0] == "aero_species":
            mass = mass.T
        out = dict(
            names=names,
            gas_names=[s.strip() for s in v["gas_species"].getncattr("names").split(",")],
            mass=mass,
            num_conc=np.asarray(v["aero_num_conc"][:], dtype=np.float64),
            gas=np.asarray(v["gas_mixing_ratio"][:], dtype=np.float64),
            species={k: np.asarray(v[nc][:]) for k, nc in SPECIES_VARS},
            env={k: np.asarray(v[nc][:]).item() for k, (nc, _) in ENV.items()},
        )
    return out


def _tar_path(root, tar):
    p = os.path.join(root, tar)
    return p if os.path.exists(p) else p + ".gz"


def _str_col(col):
    return np.array([("" if (isinstance(s, float) and np.isnan(s)) or s is None else str(s)) for s in col],
                    dtype=object)


class _BaseStates:
    """The base states of an ensemble, read from its finished release file."""

    def __init__(self, out, ens):
        self.h = h5py.File(os.path.join(out, f"{PREFIX}_{group_name(ens, 'base')}.h5"), "r")
        st = self.h["states"]
        self.row = {s.decode(): i for i, s in enumerate(st["state_id"][:])}
        self.start, self.n = st["particle_start"][:], st["n_particles"][:]
        self.gas = st["gas_mixing_ratio"][:]

    def same(self, sid, mass, num_conc, gas):
        """True if the arrays are bit-identical to those of base state sid."""
        i = self.row[sid]
        a, n = self.start[i], self.n[i]
        return (n == len(num_conc) and gas.tobytes() == self.gas[i].tobytes()
                and num_conc.tobytes() == self.h["particles/num_conc"][a:a + n].tobytes()
                and mass.tobytes() == self.h["particles/mass"][a:a + n].tobytes())


class _Appender:
    """Append rows to a chunked, compressed dataset in whole chunks."""

    def __init__(self, ds):
        self.ds, self.buf, self.nbuf = ds, [], 0

    def add(self, x):
        self.buf.append(x)
        self.nbuf += len(x)
        if self.nbuf >= CHUNK:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        x = np.concatenate(self.buf)
        n0 = self.ds.shape[0]
        self.ds.resize(n0 + len(x), axis=0)
        self.ds[n0:] = x
        self.buf, self.nbuf = [], 0


def build_group(args):
    root, out, ens, variant, rows, max_tars = args
    t0 = time.time()
    rows = rows.sort_values(["pid", "seg", "k"]).reset_index(drop=True)
    tars = list(dict.fromkeys(rows.tar))
    if max_tars:
        tars = tars[:max_tars]
        rows = rows[rows.tar.isin(tars)].reset_index(drop=True)
    path = os.path.join(out, f"{PREFIX}_{group_name(ens, variant)}.h5")
    tmp = path + ".part"
    ref = None
    n_states = len(rows)
    starts = np.zeros(n_states, np.int64)
    counts = np.zeros(n_states, np.int64)
    env = {k: np.zeros(n_states, dt) for k, (_, dt) in ENV.items()}
    gas = None
    pos = {sid: i for i, sid in enumerate(rows.state_id)}
    done = np.zeros(n_states, bool)
    copy = np.zeros(n_states, bool)             # sibling states identical to their base state
    base = None if variant == "base" else _BaseStates(out, ens)
    kw = dict(compression="gzip", compression_opts=6, shuffle=True)
    with h5py.File(tmp, "w") as h:
        pm = _Appender(h.create_dataset("particles/mass", shape=(0, 20), maxshape=(None, 20), dtype="f4",
                                        chunks=(CHUNK, 20), **kw))
        pn = _Appender(h.create_dataset("particles/num_conc", shape=(0,), maxshape=(None,), dtype="f4",
                                        chunks=(CHUNK,), **kw))
        npart = 0
        for t in tars:
            want = rows[rows.tar == t]
            members = dict(zip(want.member, want.state_id))
            got = {}
            with tarfile.open(_tar_path(root, t)) as tf:
                for m in tf:
                    if m.name in members:
                        got[members[m.name]] = _read_nc(tf.extractfile(m).read())
                        if len(got) == len(members):
                            break
            missing = set(members.values()) - set(got)
            if missing:
                raise RuntimeError(f"{t}: missing {sorted(missing)[:3]}")
            for sid in want.state_id:           # already in (pid, seg, k) order
                s = got[sid]
                i = pos[sid]
                if ref is None:
                    ref = s
                    gas = np.zeros((n_states, len(s["gas_names"])), np.float32)
                else:
                    if s["names"] != ref["names"] or s["gas_names"] != ref["gas_names"]:
                        raise RuntimeError(f"{sid}: species lists differ")
                    for k, _ in SPECIES_VARS:
                        if not np.allclose(s["species"][k], ref["species"][k], rtol=1e-12):
                            raise RuntimeError(f"{sid}: species property {k} differs")
                n = len(s["num_conc"])
                if n != rows.n_part.iloc[i]:
                    raise RuntimeError(f"{sid}: {n} particles, index says {rows.n_part.iloc[i]}")
                mass, num, gas[i] = bitround(s["mass"]), s["num_conc"].astype(np.float32), s["gas"]
                done[i] = True
                if base is not None and base.same(rows.sibling_of.iloc[i], mass, num, gas[i]):
                    copy[i] = True
                    continue
                pm.add(mass)
                pn.add(num)
                starts[i], counts[i] = npart, n
                npart += n
                for k in ENV:
                    env[k][i] = s["env"][k]
        pm.flush()
        pn.flush()
        if not done.all():
            raise RuntimeError(f"{group_name(ens, variant)}: {(~done).sum()} states not written")
        rows, starts, counts, gas = rows[~copy], starts[~copy], counts[~copy], gas[~copy]
        env = {k: v[~copy] for k, v in env.items()}
        n_states = len(rows)
        sp = h.create_group("species")
        sp.create_dataset("name", data=np.array(ref["names"], dtype=object), dtype=h5py.string_dtype())
        for k, _ in SPECIES_VARS:
            sp.create_dataset(k, data=ref["species"][k])
        h.create_dataset("gas_species/name", data=np.array(ref["gas_names"], dtype=object),
                         dtype=h5py.string_dtype())
        st = h.create_group("states")
        for c in rows.columns:
            if c in DROP_COLS:
                continue
            col = rows[c]
            if col.dtype == object or pd.api.types.is_string_dtype(col):
                st.create_dataset(c, data=_str_col(col), dtype=h5py.string_dtype(), **kw)
            else:
                st.create_dataset(c, data=col.to_numpy(), **kw)
        for k in ENV:
            st.create_dataset(k, data=env[k], **kw)
        st.create_dataset("particle_start", data=starts, **kw)
        st.create_dataset("n_particles", data=counts, **kw)
        st.create_dataset("gas_mixing_ratio", data=gas, chunks=(min(4096, n_states), gas.shape[1]), **kw)
        _attrs(h, ens, variant, n_states, npart)
    os.replace(tmp, path)
    return group_name(ens, variant), n_states, int(copy.sum()), npart, os.path.getsize(path), time.time() - t0


def _attrs(h, ens, variant, n_states, npart):
    h.attrs.update({
        "name": NAME,
        "title": TITLE,
        "version": VERSION,
        "ensemble": ens,
        "variant": variant,
        "n_states": n_states,
        "n_particles": npart,
        "license": "CC BY 4.0",
        "particles/mass": "kg of each species in each computational particle; rounded to 16 "
                          "significant bits (relative error <= 7.6e-6 of each value), float32",
        "particles/num_conc": "number concentration each computational particle represents, m^-3",
        "states/gas_mixing_ratio": "gas mixing ratios, ppb, columns as gas_species/name",
        "states/particle_start": "first row of the state's particles in particles/*",
        "states/height": "boundary-layer mixing height, m",
        "states/segment_time": "time since the start of the segment, s",
        "states/elapsed_time": "time since the start of the parcel's simulation, s",
        "siblings": "a sibling state that is bit-identical to its base state is not stored",
        "particle_presence": "masses carry numerical traces far below one molecule; define "
                             "'particle contains species X' with a threshold",
    })


def cmd_build(a):
    idx = renumber(end_states(pd.read_parquet(os.path.join(a.root, "index.parquet"))))
    os.makedirs(a.out, exist_ok=True)
    tasks = []
    for (ens, variant), rows in idx.groupby(["ens", "variant"]):
        if variant != "base" and a.max_tars:    # a partial base file may lack the base states
            continue
        if a.only and group_name(ens, variant) not in a.only:
            continue
        if os.path.exists(os.path.join(a.out, f"{PREFIX}_{group_name(ens, variant)}.h5")):
            continue
        tasks.append((a.root, a.out, int(ens), variant, rows, a.max_tars))
    tasks.sort(key=lambda t: -len(t[4]))          # longest first
    print(f"{len(idx)} end-of-segment states; {len(tasks)} files to write", flush=True)
    # the base files first: the siblings are compared with them
    for part in ([t for t in tasks if t[3] == "base"], [t for t in tasks if t[3] != "base"]):
        if not part:
            continue
        with Pool(min(a.jobs, len(part))) as p:
            for name, ns, nc, npart, sz, dt in p.imap_unordered(build_group, part, chunksize=1):
                print(f"{name:20s} {ns:7d} states {nc:6d} copies dropped {npart:10d} particles {sz / 1e9:7.2f} GB "
                      f"{sz / max(ns, 1) / 1e3:6.1f} kB/state  {dt / 60:5.1f} min", flush=True)


def read_table(path):
    with h5py.File(path, "r") as h:
        st = h["states"]
        cols = {}
        for c in st:
            if c == "gas_mixing_ratio":
                continue
            v = st[c][:]
            cols[c] = v.astype(str) if v.dtype == object else v
    df = pd.DataFrame(cols)
    df.insert(0, "file", os.path.basename(path))
    df.insert(1, "row", np.arange(len(df)))
    return df


def cmd_index(a):
    files = sorted(glob.glob(os.path.join(a.out, f"{PREFIX}_ens*.h5")))
    df = pd.concat([read_table(f) for f in files], ignore_index=True)
    df.to_parquet(os.path.join(a.out, "index.parquet"), index=False)
    print(f"{len(files)} files, {len(df)} states, {df.n_particles.sum()} particles, "
          f"{sum(os.path.getsize(f) for f in files) / 1e9:.1f} GB")
    print(df.groupby("split").size())


def _copies_in_release(args):
    """Number of stored sibling states of an ensemble and how many equal their base state."""
    out, ens = args
    base, n, same = _BaseStates(out, ens), 0, 0
    for v in ("internal", "diverse"):
        with h5py.File(os.path.join(out, f"{PREFIX}_{group_name(ens, v)}.h5"), "r") as h:
            st = h["states"]
            of, a0, cnt, gas = (st[c][:] for c in ("sibling_of", "particle_start", "n_particles", "gas_mixing_ratio"))
            for i in range(len(of)):
                s = slice(a0[i], a0[i] + cnt[i])
                n += 1
                if cnt[i] == base.n[base.row[of[i].decode()]]:
                    same += base.same(of[i].decode(), h["particles/mass"][s], h["particles/num_conc"][s], gas[i])
    return n, same


def _verify_siblings(a, rel, exp, rng):
    """The states left out are sibling states that equal their base state, and no stored one does."""
    assert set(rel.state_id) <= set(exp.state_id), "states that are not end-of-segment states"
    gone = exp[~exp.state_id.isin(rel.state_id)]
    assert (gone.variant != "base").all(), "base states are missing"
    with Pool(16) as p:
        n, same = np.sum(p.map(_copies_in_release, [(a.out, int(e)) for e in sorted(rel.ens.unique())]), axis=0)
    print(f"{len(gone)} sibling states left out; {n} stored, of which {same} equal their base state")
    assert same == 0, "stored siblings that equal their base state"
    pick = gone.iloc[rng.choice(len(gone), min(a.n, len(gone)), replace=False)]
    base = {e: _BaseStates(a.out, e) for e in pick.ens.unique()}
    for _, L in pick.iterrows():
        with tarfile.open(_tar_path(a.root, L.tar)) as tf:
            s = _read_nc(tf.extractfile(L.member).read())
        assert base[L.ens].same(L.sibling_of, bitround(s["mass"]), s["num_conc"].astype(np.float32),
                                s["gas"].astype(np.float32)), f"{L.state_id} was left out but differs from its base state"
    print(f"{len(pick)} of the states left out read from the originals: all equal their base state")


def cmd_verify(a):
    rel = pd.read_parquet(os.path.join(a.out, "index.parquet"))
    lib = renumber(pd.read_parquet(os.path.join(a.root, "index.parquet"))).set_index("state_id")
    exp = end_states(lib.reset_index())
    assert rel.state_id.is_unique
    rng = np.random.default_rng(0)
    if not a.partial:
        _verify_siblings(a, rel, exp, rng)
    pick = rel.iloc[rng.choice(len(rel), min(a.n, len(rel)), replace=False)]
    worst = dict(mass=0.0, num=0.0, gas=0.0, N_tot=0.0, M_tot=0.0, zeroed=0)
    bound = 2.0 ** -(KEEP_BITS + 1) * (1 + 1e-6) + 2.0 ** -24
    for _, r in pick.iterrows():
        L = lib.loc[r.state_id]
        with tarfile.open(_tar_path(a.root, L.tar)) as tf:
            s = _read_nc(tf.extractfile(L.member).read())
        with h5py.File(os.path.join(a.out, r.file), "r") as h:
            a0, n = int(h["states/particle_start"][r.row]), int(h["states/n_particles"][r.row])
            M = h["particles/mass"][a0:a0 + n].astype(np.float64)
            N = h["particles/num_conc"][a0:a0 + n].astype(np.float64)
            G = h["states/gas_mixing_ratio"][r.row].astype(np.float64)
            assert h["states/state_id"][r.row].decode() == r.state_id
        normal = s["mass"] >= np.finfo(np.float32).tiny
        e = np.abs(M[normal] / s["mass"][normal] - 1)
        worst["mass"] = max(worst["mass"], e.max() if e.size else 0.0)
        worst["zeroed"] += int(((s["mass"] > 0) & (M == 0) & normal).sum())
        worst["num"] = max(worst["num"], np.abs(N / s["num_conc"] - 1).max())
        g = s["gas"] >= np.finfo(np.float32).tiny       # nighttime O1D etc. underflow to 0
        worst["gas"] = max(worst["gas"], np.abs(G[g] / s["gas"][g] - 1).max())
        worst["N_tot"] = max(worst["N_tot"], abs(N.sum() / 1e6 / L.N_tot - 1))
        mt = (N * M[:, :-1].sum(1)).sum() * 1e9      # dry, ug m^-3 (H2O is the last species)
        if L.M_tot > 0:
            worst["M_tot"] = max(worst["M_tot"], abs(mt / L.M_tot - 1))
    print(f"{len(pick)} states checked against the originals: " + ", ".join(f"{k} {v:.2e}" if isinstance(v, float)
          else f"{k} {v}" for k, v in worst.items()))
    ok = worst["mass"] <= bound and worst["zeroed"] == 0 and worst["num"] < 1e-7 and worst["gas"] < 1e-7
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("root")
    b.add_argument("out")
    b.add_argument("--jobs", type=int, default=48)
    b.add_argument("--only", nargs="*")
    b.add_argument("--max-tars", type=int, default=0)
    i = sub.add_parser("index")
    i.add_argument("out")
    v = sub.add_parser("verify")
    v.add_argument("root")
    v.add_argument("out")
    v.add_argument("--n", type=int, default=300)
    v.add_argument("--partial", action="store_true", help="release built with --only/--max-tars")
    a = p.parse_args()
    {"build": cmd_build, "index": cmd_index, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
