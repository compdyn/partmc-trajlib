"""Time-step test of the library: the same parcels at 60 s against the library's 300 s, with the
Monte Carlo noise (the same parcels with another random seed) as the yardstick.

  python experiments/timestep_test.py RUN_DIR SEED_DIR DT_DIR

RUN_DIR is the run ensemble (runs/ens304), SEED_DIR its repetition with another random seed
(experiments/ens304_seed1), DT_DIR the replay at 60 s (experiments/ens304_dt60). Each holds diag_depth2.csv (the diagnostics of the
states at depth >= 2). Prints, for each quantity, the median and 90th percentile of the difference
from the library state (relative for concentrations and masses, absolute for kappa, chi and
fractions), for the repetition with another seed ("seed twin") and the 60 s replay, for all states and for the remote classes
(marine, polar, free troposphere: weak nucleation) and the other classes.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

REL = ["N_gt10", "N_lt100", "N_100_1000", "Dg_num", "CCN_0.1", "CCN_0.3", "PM1", "M_tot", "M_SO4", "M_NH4",
       "M_NO3", "M_BC"]
ABS = ["kappa_mean_gt50", "kappa_std_gt50", "chi_species", "chi_hyg", "frac_N_bc_gt100"]
REMOTE = {"marine", "polar", "free_troposphere"}

run, twin, dt = sys.argv[1:4]
orig = pd.read_csv(os.path.join(run, "diag_depth2.csv")).set_index("file")
cls = {}
for line in open(os.path.join(run, "log.jsonl")):
    r = json.loads(line)
    if "pid" in r:
        cls[(r["pid"], r["seg"])] = r["regime"]


def diffs(d):
    x = pd.read_csv(os.path.join(d, "diag_depth2.csv"))
    x["key"] = x.file.str.replace(d.rstrip("/") + "/", run.rstrip("/") + "/", regex=False)
    x = x[x.key.isin(orig.index)].set_index("key")
    o = orig.loc[x.index]
    p = x.index.str.extract(r"/p(\d{5})/s(\d\d)/")
    x["regime"] = [cls.get((int(a), int(b)), "?") for a, b in zip(p[0], p[1])]
    out = {}
    for c in REL:
        out[c] = (x[c] - o[c]).abs() / o[c].abs().where(o[c].abs() > 0)
    for c in ABS:
        out[c] = (x[c] - o[c]).abs()
    out = pd.DataFrame(out)
    out["remote"] = x.regime.isin(REMOTE).to_numpy()
    return out


S, D = diffs(twin), diffs(dt)
print(f"pairs: seed twin {len(S)}, 60 s {len(D)}; remote share {D.remote.mean():.2f}")
for name, sel in (("all", lambda d: d), ("remote classes", lambda d: d[d.remote]),
                  ("other classes", lambda d: d[~d.remote])):
    s, d = sel(S), sel(D)
    print(f"\n{name}: {len(s)} / {len(d)} pairs")
    print(f"  {'quantity':18s} {'seed med':>9s} {'seed p90':>9s} {'60s med':>9s} {'60s p90':>9s} {'p90 ratio':>9s}")
    for c in REL + ABS:
        a, b = s[c].dropna(), d[c].dropna()
        if len(a) and len(b):
            pa, pb = np.percentile(a, 90), np.percentile(b, 90)
            print(f"  {c:18s} {a.median():9.4f} {pa:9.4f} {b.median():9.4f} {pb:9.4f} {pb / pa if pa else np.nan:9.2f}")
