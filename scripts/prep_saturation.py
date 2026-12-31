"""Coverage of the global model's pooled populations by the release as ensembles are added,
and the air-mass shares of the classes at the arrival points of the ERA5 trajectories.

    python scripts/prep_saturation.py OUT

Writes OUT/saturation.csv and OUT/airmass_share.json (the files of data/).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scenlib import paths  # noqa: E402

REL = paths.RELEASE
MODEL_CSV = f"{paths.MODEL}/pooled_ockappa0.001.csv"
INORG = ["SO4", "NO3", "NH4", "Cl", "Na", "MSA", "CO3", "Ca"]
ACCUM = [("N_100_1000", "log", 0.1), ("CCN_0.3", "log", 0.1), ("PM1", "log", 0.1),
         ("kappa_mean_gt50", "lin", 0.05), ("frac_N_rbc_gt100", "lin", 0.02),
         ("inorg_frac", "lin", 0.05), ("bc_frac", "lin", 0.01)]
OUT = sys.argv[1]
rng = np.random.default_rng(1)
tol = np.array([t for _, _, t in ACCUM])


def features(d):
    d = d.copy()
    d["inorg_frac"] = sum(d["M_" + s] for s in INORG) / d["M_tot"]
    d["bc_frac"] = d["M_BC"] / d["M_tot"]
    X = np.column_stack([np.log10(np.maximum(d[c].to_numpy(float), 1e-30)) if t == "log"
                         else d[c].to_numpy(float) for c, t, _ in ACCUM])
    ok = np.isfinite(X).all(1) & (d["N_gt10"].to_numpy() > 0) & (d["M_tot"].to_numpy() > 0)
    return X / tol, ok


need = sorted({"N_gt10", "M_tot", "CCN_0.3", "M_BC", "N_100_1000", "PM1", "kappa_mean_gt50",
               "frac_N_rbc_gt100"} | {"M_" + s for s in INORG})
idx = pd.read_parquet(f"{REL}/index.parquet", columns=need + ["ens", "regime", "variant"])
XL, ok = features(idx)
XL, ens, reg = XL[ok], idx.ens.to_numpy()[ok], idx.regime.to_numpy()[ok]
isbase = (idx.variant == "base").to_numpy()[ok]
mp = pd.read_csv(MODEL_CSV, comment="#")
XM, okM = features(mp)
XM, w = XM[okM], mp.air_mass_kg.to_numpy(float)[okM]
enses = np.unique(ens)
rows = []
for n in (1, 2, 4, 8, 12, 15, 16):
    for rep in range(1 if n == 16 else 4):
        sub = rng.choice(enses, n, replace=False)
        tree = cKDTree(XL[np.isin(ens, sub)])
        d = tree.query(XM, p=np.inf)[0]
        r = {"n_ens": n, "rep": rep, "uncovered1": w[d > 1].sum() / w.sum(), "uncovered2": w[d > 2].sum() / w.sum()}
        if n < 16:                         # novelty: base states of a held-out ensemble with no state nearby
            held = rng.choice(np.setdiff1d(enses, sub))
            h = np.flatnonzero((ens == held) & isbase)
            h = rng.choice(h, min(len(h), 8000), replace=False)
            dh = tree.query(XL[h], p=np.inf)[0]
            r["novel1"], r["novel2"] = (dh > 1).mean(), (dh > 2).mean()
            if n == 15:
                for c in np.unique(reg):
                    m = reg[h] == c
                    r[f"novel1_{c}"] = (dh[m] > 1).mean() if m.any() else np.nan
        rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/saturation.csv", index=False, float_format="%.5f")

b = np.load(f"{paths.TRAJ}/traj_bank_2022.npz")
wt, m, c = b["weight"].astype(float), b["main"], b["arr_class"]
names = [str(x) for x in b["classes"]]
s = np.array([wt[m & (c == i)].sum() for i in range(len(names))])
json.dump({"classes": names, "arrival_share": (s / s.sum()).tolist(), "n_trajectories": int(m.sum()),
           "n_supplement": int((~m).sum())}, open(f"{OUT}/airmass_share.json", "w"), indent=1)
print(pd.DataFrame(rows).groupby("n_ens").mean(numeric_only=True).round(4).T.to_string())
