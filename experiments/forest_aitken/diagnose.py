"""Particle numbers of the forest states at pressures above 900 hPa: the states of the library and the same
states of the replays (same parcels, segments and output times).

    python diagnose.py RUNS WORK_DIR OUT.csv VARIANT [VARIANT ...]
"""
import glob
import math
import os
import sys
import tarfile

import netCDF4
import numpy as np
import pandas as pd

R, W, OUT, *VARS = sys.argv[1:]
P_STP, T_STP = 101325.0, 273.15


def diag(d):
    v = d.variables
    names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
    mass = np.asarray(v["aero_particle_mass"][:], float)
    if mass.shape[1] != len(names):
        mass = mass.T
    rho = np.asarray(v["aero_density"][:], float)
    T, P = float(v["temperature"][...]), float(v["pressure"][...])
    n = np.asarray(v["aero_num_conc"][:], float) * (P_STP / P) * (T / T_STP) / 1e6
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    dd = (6 * (mass[:, dry] / rho[dry]).sum(1) / math.pi) ** (1 / 3)
    return dict(N_ait=n[(dd >= 12e-9) & (dd < 80e-9)].sum(), N_acc=n[(dd >= 80e-9) & (dd < 500e-9)].sum(),
                N_3_12=n[(dd >= 3e-9) & (dd < 12e-9)].sum(), n_comp=len(n))


x = pd.read_parquet(f"{R}/index.parquet")
pids = sorted({int(os.path.basename(p)[1:]) for p in glob.glob(f"{W}/out_{VARS[0]}/p*")})
x = x[(x.ens == 305) & (x.variant == "base") & (x.regime == "forest") & (x.pressure > 900e2) & x.pid.isin(pids)]
rows = []
for _, r in x.iterrows():
    out = dict(state_id=r.state_id, w=r.w_airmass if r.w_airmass == r.w_airmass else 0.0)
    with tarfile.open(f"{R}/{r.tar}") as t:
        out.update({f"orig_{k}": v for k, v in diag(netCDF4.Dataset("x", memory=t.extractfile(r.member).read())).items()})
    for V in VARS:
        f = f"{W}/out_{V}/{r.member}"
        if os.path.exists(f):
            with netCDF4.Dataset(f) as d:
                out.update({f"{V}_{k}": v for k, v in diag(d).items()})
    rows.append(out)
df = pd.DataFrame(rows)
cols = [f"{V}_N_ait" for V in VARS if f"{V}_N_ait" in df]
print(f"{len(df)} states; {df[cols].notna().all(1).sum()} present in every replay (used below)")
df = df[df[cols].notna().all(1)].reset_index(drop=True)
df.to_csv(os.path.join(W, OUT), index=False)


def wq(s, w, q=.5):
    ok = s.notna()
    s, w = s[ok].to_numpy(), w[ok].to_numpy() + 1e-12
    o = np.argsort(s); c = np.cumsum(w[o]) / w.sum()
    return s[o][np.searchsorted(c, q)]


print(f"{len(df)} forest states (>900 hPa) of {len(pids)} parcels")
for V in ["orig"] + VARS:
    if f"{V}_N_ait" not in df:
        continue
    ok = df[f"{V}_N_ait"].notna()
    print(f"{V:7s} n={ok.sum():4d}  N_ait p25/p50/p75 " + " ".join(f"{wq(df[f'{V}_N_ait'], df.w, q):7.0f}" for q in (.25, .5, .75))
          + f"   N_3-12 p50 {wq(df[f'{V}_N_3_12'], df.w):7.0f}   N_acc p50 {wq(df[f'{V}_N_acc'], df.w):6.0f}"
          + f"   N_ait>N_acc {((df[f'{V}_N_ait'] > df[f'{V}_N_acc']) * df.w)[ok].sum() / df.w[ok].sum():.2f}"
          + f"   comp particles p50 {df[f'{V}_n_comp'].median():.0f}")
