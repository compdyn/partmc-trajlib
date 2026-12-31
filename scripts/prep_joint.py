"""Joint test of the library against the ATom samples below 3 km: aerosol, CO, humidity and
pressure in one state. Also the CO, temperature and pressure of the remote states.

  python scripts/prep_joint.py [OUT]

Reads atom.npz (the ATom samples) and release_obs.npz from scenlib.paths.OBS (the same quantities
 for every state of the release, from prep_release_obs.py). Writes OUT/joint_atom.json (default: data/).

A sample is matched if one state of the marine, polar or free troposphere class agrees with it
in all of: Aitken-mode number, accumulation-mode number and non-refractory mass within a factor
of 2, BC mass within a factor of 3 in (1 ng m-3 + BC), CO within 20 ppb, relative humidity
within 15 points and pressure within 30 hPa. A second number also asks for the organic fraction
of the non-refractory mass within 0.15.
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

LOCAL = paths.OBS
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
REMOTE = ["marine", "polar", "free_troposphere"]

o = np.load(os.path.join(LOCAL, "atom.npz"), allow_pickle=True)
ob = pd.DataFrame({k: o[k] for k in ("N_ait", "N_acc", "nr_mass", "bc_sp2", "rh", "pressure", "altitude",
                                      "org_frac_nr", "so4_frac_nr", "lat")})
ob["CO"] = o["co"]
if np.nanmax(ob.rh) < 5:
    ob["rh"] *= 100
ob = ob[(ob.altitude <= 3000) & (ob.N_ait > 0) & (ob.N_acc > 0) & (ob.nr_mass > 0) & (ob.bc_sp2 >= 0)].dropna(
    subset=["CO", "rh", "org_frac_nr"])

R = np.load(os.path.join(LOCAL, "release_obs.npz"), allow_pickle=True)
lib = pd.DataFrame({k: R[k] for k in ("state_id", "variant", "regime", "ens", "split", "w_airmass", "depth", "N_ait",
                                       "N_acc", "nr_mass", "bc_sp2", "relative_humidity", "pressure", "temperature",
                                       "org_frac_nr", "latitude", "CO", "O3")})
lib["rh"] = 100 * lib.relative_humidity
lib["pid"] = lib.state_id.str.split("_").str[2].astype(int)
x = lib[lib.regime.isin(REMOTE) & (lib.N_ait > 0) & (lib.N_acc > 0) & (lib.nr_mass > 0)].dropna(
    subset=["CO", "rh", "org_frac_nr"])


def C(z):
    return np.column_stack([np.log(z.N_ait) / np.log(2), np.log(z.N_acc) / np.log(2), np.log(z.nr_mass) / np.log(2),
                            np.log1p(z.bc_sp2) / np.log(3), z.CO / 20, z.rh / 15, z.pressure / 3000,
                            z.org_frac_nr.astype(float) / 0.15])


M = {"all": np.ones(len(ob), bool),
     "polluted": ((ob.CO >= 120) & (ob.N_acc >= 300)).values,
     "clean_aitken": ((ob.CO < 70) & (ob.N_ait >= 300)).values,
     "few_accumulation": (ob.N_acc < 30).values,
     "850_980hPa": ob.pressure.between(85000, 98000).values,
     "sulfate_rich": (ob.so4_frac_nr > 0.8).values,
     "above_900hPa": (ob.pressure > 90000).values,
     "below_900hPa": (ob.pressure <= 90000).values}
A = C(ob)
out = {"n_obs": {k: int(v.sum()) for k, v in M.items()}, "n_states_remote": int(len(x)),
       "n_states_remote_base": int((x.variant == "base").sum()), "obs_pressure_min_hPa": float(ob.pressure.min() / 100)}


def cover(B):
    t7, t8 = cKDTree(B[:, :7]), cKDTree(B[:, :8])
    d7 = t7.query(A[:, :7], p=np.inf)[0]
    d8 = t8.query(A, p=np.inf)[0]
    return {k: [float((d7[v] <= 1).mean()), float((d8[v] <= 1).mean())] for k, v in M.items()}, d7


out["all_states"], d7 = cover(C(x))
out["base_states"], _ = cover(C(x[x.variant == "base"]))
out["train_states"], _ = cover(C(x[x.split == "train"]))
# which quantity is farthest at the nearest state, for the samples without a match
B = C(x)
j = cKDTree(B[:, :7]).query(A[:, :7], p=np.inf)[1]
far = np.abs(A[:, :7] - B[j, :7])
names = ["N_ait", "N_acc", "nr_mass", "bc", "CO", "rh", "pressure"]
un = d7 > 1
out["unmatched_exceeds"] = {n: float((far[un, i] > 1).mean()) for i, n in enumerate(names)}
# subsets of the base states: one state per parcel, 500 and 4000 states, 40 draws
xb = x[x.variant == "base"]
Bb, key = C(xb), (xb.ens.values * 100000 + xb.pid.values)
rng = np.random.default_rng(1)
for n in (500, 4000):
    r = []
    for _ in range(40):
        q = rng.permutation(len(xb))
        q = q[np.unique(key[q], return_index=True)[1]]
        q = rng.choice(q, n, replace=False)
        r.append((cKDTree(Bb[q][:, :7]).query(A[:, :7], p=np.inf)[0] <= 1).mean())
    out[f"subset_{n}"] = [float(np.mean(r)), float(np.min(r)), float(np.max(r))]

# CO by latitude, remote classes (base states, pressure above 700 hPa) and ATom below 3 km
bands = [(-90, -40), (-40, -10), (-10, 20), (20, 50), (50, 90)]
xb7 = xb[xb.pressure >= 70000]
out["co_by_latitude"] = []
for lo, hi in bands:
    a, l = ob.CO[ob.lat.between(lo, hi)], xb7.CO[xb7.latitude.between(lo, hi)]
    out["co_by_latitude"].append(dict(lat=[lo, hi], n_obs=int(len(a)), n_lib=int(len(l)),
                                      obs=[float(v) for v in np.percentile(a, [5, 50, 95])],
                                      lib=[float(v) for v in np.percentile(l, [5, 50, 95])]))
out["co_remote_q"] = {"obs": [float(v) for v in np.percentile(ob.CO, [5, 50, 95])],
                      "lib": [float(v) for v in np.percentile(xb7.CO, [5, 50, 95])]}
mar = lib[(lib.variant == "base") & (lib.regime == "marine")]
al = mar.latitude.abs()
out["marine_tropics_T_below_288"] = float((mar.temperature[al < 23] < 288).mean())
out["marine_tropics_T_q"] = [float(v) for v in np.percentile(mar.temperature[al < 23], [5, 50, 95])]
out["marine_highlat_T_above_293"] = float((mar.temperature[al > 50] > 293).mean())
out["remote_share_850_980hPa"] = {"lib": float(xb.pressure.between(85000, 98000).mean()),
                                  "obs": float(M["850_980hPa"].mean())}
out["remote_share_above_900hPa"] = {"lib": float((xb.pressure > 90000).mean()), "obs": float(M["above_900hPa"].mean())}
pol = (xb.CO >= 120) & (xb.N_acc >= 300)
out["polluted_share"] = {"lib": float(pol.mean()), "obs": float(M["polluted"].mean())}
with open(os.path.join(OUT, "joint_atom.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
