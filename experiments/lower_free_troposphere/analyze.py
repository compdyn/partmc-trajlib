"""The quantities of the ATom comparison for the states at pressures below 900 hPa of one replay, or of the
original parcels.

    python analyze.py DIR NAME OUT.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from scenlib import paths  # noqa: E402
from scenlib.obs_atom import _lib_state  # noqa: E402

D, NAME, OUT = sys.argv[1:4]
RES = os.path.join(ROOT, "data", "experiments", "lower_free_troposphere")
dmid = np.load(os.path.join(paths.OBS, "atom.npz"))["dmid"]
x = pd.read_parquet(os.path.join(paths.RUNS, "index.parquet"))
pids = [int(p) for p in open(f"{RES}/pids.txt").read().split(",")]
t = x[(x.ens == 302) & (x.variant == "base") & x.pid.isin(pids) & (x.pressure <= 900e2) & x.regime.isin(["marine", "polar", "free_troposphere"])]
t = t[["pid", "seg", "k", "regime", "w_airmass", "pressure", "n_events", "depth"]].copy()
t["path"] = [f"{D}/p{p:05d}/s{s:02d}/out/seg_0001_{k:08d}.nc" for p, s, k in zip(t.pid, t.seg, t.k)]
edges = np.sqrt(dmid[1:] * dmid[:-1])
dlog = np.diff(np.log10(np.concatenate([[dmid[0] ** 2 / edges[0]], edges, [dmid[-1] ** 2 / edges[-1]]])))


def one(path):
    if not os.path.exists(path):
        return None
    r, y = _lib_state((path, dmid))
    for lo in (150e-9, 250e-9, 400e-9):
        r[f"N_gt{lo * 1e9:.0f}"] = float((y * dlog)[(dmid >= lo) & (dmid < 1e-6)].sum())
    return r


with ProcessPoolExecutor(64) as ex:
    res = list(ex.map(one, t.path))
keep = ["N_ait", "N_acc", "nr_mass", "org_frac_nr", "so4_frac_nr", "no3_frac_nr", "dip2", "N_gt150", "N_gt250", "N_gt400",
        "kappa_nr", "f_bb", "bc_sp2"]
for k in keep:
    t[k] = [r[k] if r is not None else np.nan for r in res]
t["exp"] = NAME
t.drop(columns="path").to_csv(OUT, index=False)
print(NAME, "states", int(t.N_acc.notna().sum()), "of", len(t))
