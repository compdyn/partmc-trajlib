"""Gas mixing ratios and aerosol mass of the base states against the generation depth.

Reads only the tables per state of the release:

    python scripts/prep_depth.py OUT.csv

Rows with set "depth": medians over the base states of one class in one range of depth.
Rows with set "band": air-mass-weighted quantiles over the base states of the remote classes
(marine, polar, free troposphere) in the three pressure ranges of the ATom comparison.
Gases in ppb, masses in ug m-3 (ambient), number in cm-3 (ambient).
"""
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scenlib import paths  # noqa: E402

REL = paths.RELEASE
GAS = ["O3", "CO", "HNO3", "HCl", "PAN", "SO2", "NH3"]
ORG = ["OC", "ALK1", "API1", "API2", "ARO1", "ARO2", "LIM1", "LIM2", "OLE1", "MSA"]
AER = ["M_SO4", "M_NO3", "M_NH4", "M_Cl", "N_100_1000"]
DEPTH = [1, 4, 10, 20, 40, 1000]
BANDS = [(900e2, 2e5), (750e2, 900e2), (650e2, 750e2)]
REMOTE = ("marine", "polar", "free_troposphere")
dec = lambda a: [x.decode() if isinstance(x, bytes) else x for x in a]

rows = []
for f in sorted(glob.glob(REL + "/trajlib_ens??_base.h5")):
    with h5py.File(f, "r") as h:
        s = h["states"]
        names = [n.strip() for n in dec(h["gas_species/name"][:])]
        d = pd.DataFrame({c: s[c][:] for c in AER + ["depth", "pressure", "w_airmass"] + ["M_" + o for o in ORG]})
        d["regime"] = dec(s["regime"][:])
        g = s["gas_mixing_ratio"][:]
        for n in GAS:
            d[n] = g[:, names.index(n)]
        rows.append(d)
d = pd.concat(rows, ignore_index=True)
d["M_org"] = sum(d["M_" + o] for o in ORG)
d["NR"] = d.M_SO4 + d.M_NO3 + d.M_NH4 + d.M_org
Q = GAS + ["NR", "M_SO4", "M_NO3", "M_NH4", "M_Cl", "M_org", "N_100_1000"]
out = []
d["bin"] = pd.cut(d.depth, DEPTH)
for (reg, b), x in d.groupby(["regime", "bin"], observed=True):
    out.append(dict(set="depth", regime=reg, lo=b.left + 1, hi=b.right, stat="p50", n=len(x), **x[Q].median().to_dict()))


def wq(x, w, q):
    ok = np.isfinite(x) & (w > 0)
    o = np.argsort(x[ok])
    c = np.cumsum(w[ok][o])
    return float(np.interp(q * c[-1], c, x[ok][o]))


for i, (plo, phi) in enumerate(BANDS):
    x = d[(d.pressure > plo) & (d.pressure <= phi) & d.regime.isin(REMOTE)]
    for q in (0.05, 0.5, 0.95):
        out.append(dict(set="band", regime="remote", lo=plo / 100, hi=phi / 100, stat=f"p{q * 100:g}", n=len(x),
                        **{k: wq(x[k].values.astype(float), x.w_airmass.values, q) for k in Q}))
pd.DataFrame(out).to_csv(sys.argv[1], index=False, float_format="%.4g")
print(f"wrote {sys.argv[1]}: {len(out)} rows from {len(d)} base states")
