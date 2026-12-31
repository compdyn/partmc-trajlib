"""Monte Carlo noise and redundancy of the library, from the index of the full library and the
seed pairs (5% of the parcels of run ensemble 304 repeated with another random seed).

  python scripts/prep_redundancy.py [OUT]

Reads (not in the repository; see scenlib.paths):
  runs/index.parquet                          index of the full library
  experiments/ens304_seed1/diag_depth2.csv    diagnostics of the repeated states
Writes OUT/redundancy.json (default: data/).

States are points in a standardized space of 13 diagnostics (COVER below). The
noise distance is the distance between a state and its seed pair (its twin in the code). The script gives the share of the
variance of each diagnostic that is noise, the share of states with a state of another parcel
within the noise distance (in their own ensemble and in another ensemble), and the number of
states that are left if states within the noise distance of each other are counted once.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from scenlib import paths  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
COVER = [("N_gt10", "log"), ("PM1", "log"), ("M_tot", "log"), ("Dg_num", "log"), ("sigma_g_num", "lin"),
         ("kappa_mean_gt50", "lin"), ("kappa_std_gt50", "lin"), ("ccn03_frac", "lin"), ("chi_species", "lin"),
         ("chi_hyg", "lin"), ("frac_N_bc_gt100", "lin"), ("inorg_frac", "lin"), ("bc_frac", "lin")]
INORG = ("SO4", "NO3", "NH4", "Cl", "Na", "MSA", "CO3", "Ca")


def descriptors(d):
    d = d.copy()
    d["ccn03_frac"] = d["CCN_0.3"] / d["N_gt10"]
    d["inorg_frac"] = sum(d["M_" + s] for s in INORG) / d["M_tot"]
    d["bc_frac"] = d["M_BC"] / d["M_tot"]
    X = np.column_stack([np.log10(np.maximum(d[k].values, 1e-30)) if t == "log" else d[k].values for k, t in COVER])
    return X


def greedy_cover(Z, eps, rng):
    tree = cKDTree(Z)
    covered = np.zeros(len(Z), bool)
    centers = 0
    for i in rng.permutation(len(Z)):
        if covered[i]:
            continue
        centers += 1
        covered[tree.query_ball_point(Z[i], eps)] = True
    return centers


rng = np.random.default_rng(0)
idx = pd.read_parquet(os.path.join(paths.RUNS, "index.parquet"))
b = idx[(idx.variant == "base") & (idx.N_gt10 > 0) & (idx.M_tot > 0)].reset_index(drop=True)
X = descriptors(b)
ok = np.isfinite(X).all(1)
b, X = b[ok].reset_index(drop=True), X[ok]
mu, sd = X.mean(0), X.std(0) + 1e-12
Z = (X - mu) / sd
out = {"n_base_states": int(len(Z)), "descriptors": [k for k, _ in COVER]}

# 1. noise from the twins
t = pd.read_csv(os.path.join(paths.EXPERIMENTS, "ens304_seed1", "diag_depth2.csv"))
m = t.file.str.extract(r"/p(\d{5})/s(\d{2})/out/[^/]*_(\d{8})\.nc$").astype(int)
t["state_id"] = ["304_base_%d_%d_%d" % (p, s, k) for p, s, k in zip(m[0], m[1], m[2])]
t = t[(t.N_gt10 > 0) & (t.M_tot > 0)]
pos = pd.Series(np.arange(len(b)), index=b.state_id.values)
t = t[t.state_id.isin(pos.index)]
T = descriptors(t)
okt = np.isfinite(T).all(1)
t, T = t[okt], T[okt]
bi = pos[t.state_id.values].values
D = (T - mu) / sd - Z[bi]
d_twin = np.sqrt((D ** 2).sum(1))
eps, eps90 = float(np.median(d_twin)), float(np.percentile(d_twin, 90))
rand = np.sqrt(((Z[rng.integers(len(Z), size=20000)] - Z[rng.integers(len(Z), size=20000)]) ** 2).sum(1))
out.update(n_twin_pairs=int(len(t)), n_twin_parcels=int(m.loc[t.index, 0].nunique()), twin_median=eps, twin_p90=eps90,
           random_pair_median=float(np.median(rand)),
           noise_variance_share={k: float(D[:, j].var() / 2) for j, (k, _) in enumerate(COVER)})

# 2. nearest state of another parcel: own ensemble and another ensemble
enses = sorted(b.ens.unique())
rows = []
for i, e in enumerate(enses):
    own = np.flatnonzero(b.ens.values == e)
    oth = np.flatnonzero(b.ens.values == enses[(i + 1) % len(enses)])
    q = rng.choice(own, min(5000, len(own)), replace=False)
    dd, ii = cKDTree(Z[own]).query(Z[q], k=32)
    dd = np.where(b.pid.values[own[ii]] == b.pid.values[q][:, None], np.inf, dd)
    rows.append(pd.DataFrame(dict(regime=b.regime.values[q], d_own=dd.min(1), d_other=cKDTree(Z[oth]).query(Z[q], k=1)[0])))
nn = pd.concat(rows, ignore_index=True)
out.update(nn_own_median=float(nn.d_own.median()), nn_other_median=float(nn.d_other.median()),
           own_within=float((nn.d_own < eps).mean()), other_within=float((nn.d_other < eps).mean()),
           own_within90=float((nn.d_own < eps90).mean()), other_within90=float((nn.d_other < eps90).mean()))

# 3. states counted once within the noise distance
for name, r_ in (("median", eps), ("p90", eps90)):
    n_all = greedy_cover(Z, r_, rng)
    by = {}
    for r, g in b.groupby("regime"):
        by[r] = greedy_cover(Z[g.index.values], r_, rng) / len(g)
    out["distinct_share_" + name] = n_all / len(Z)
    out["distinct_share_by_class_" + name] = by
    print(name, r_, n_all / len(Z), by, flush=True)

with open(os.path.join(OUT, "redundancy.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=1))
print(out["noise_variance_share"])
