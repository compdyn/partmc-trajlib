"""Table of the replays: medians over their states, weighted by the air mass.

    python compare.py [DIR]

DIR holds the files res_*.csv of analyze.py (default: the results of the paper).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "experiments", "lower_free_troposphere")
W = sys.argv[1] if len(sys.argv) > 1 else RES
x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{W}/res_*.csv"))])
pids = [int(p) for p in open(f"{RES}/pids.txt").read().split(",")]
x = x[x.pid.isin(pids)]
key = ["pid", "seg", "k"]
ok = x.dropna(subset=["N_acc"]).groupby(key).exp.nunique()
full = ok[ok == x.exp.nunique()].index
x = x.set_index(key).loc[lambda d: d.index.isin(full)].reset_index()
def wq(v, w): k = np.isfinite(v) & (w > 0); v, w = v[k], w[k]; i = np.argsort(v); c = np.cumsum(w[i]); return v[i][np.searchsorted(c, .5 * c[-1])]
b = x[x.exp == "base"].set_index(key)
rows = []
for e, s in x.groupby("exp"):
    s = s.set_index(key).loc[b.index]; w = s.w_airmass.values
    rows.append(dict(exp=e, n=len(s), N_ait=wq(s.N_ait.values, w), N_acc=wq(s.N_acc.values, w), nr=wq(s.nr_mass.values, w),
                     org=wq((s.nr_mass * s.org_frac_nr).values, w), so4=wq((s.nr_mass * s.so4_frac_nr).values, w),
                     N_gt250=wq(s.N_gt250.values, w), bimodal=np.average(s.dip2 < 0.7, weights=w),
                     r_Nacc=wq((s.N_acc / b.N_acc).values, w), r_nr=wq((s.nr_mass / b.nr_mass).values, w)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
o = x[x.exp == "orig"].set_index(key).loc[b.index]
print("replay base vs original: max rel diff N_acc", np.nanmax(abs(b.N_acc / o.N_acc - 1)), "nr", np.nanmax(abs(b.nr_mass / o.nr_mass - 1)))
