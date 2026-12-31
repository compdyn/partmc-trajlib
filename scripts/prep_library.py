"""Reduce the library and its reference data to the small files the figures need.

Reads the release, the full index, the trajectory data and the pooled populations of the global
model in the directories of scenlib.paths, and writes only to OUT (the files are those of data/):

    python scripts/prep_library.py OUT
"""
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scenlib import partmc_io as pio, paths, traj_classes as tc  # noqa: E402

REL, TRAJ = paths.RELEASE, paths.TRAJ
ENS = f"{paths.RUNS}/ens304"                       # ensemble 4 of the release
SEED1 = f"{paths.EXPERIMENTS}/ens304_seed1"        # its seed pairs (experiments/replay_ensemble4.sbatch)
FULL_INDEX = f"{paths.RUNS}/index.parquet"
MODEL_CSV = f"{paths.MODEL}/pooled_ockappa0.001.csv"
CLASSES = ["urban", "polluted_continental", "forest", "biomass_burning", "marine",
           "coastal_shipping", "dust", "polar", "free_troposphere"]
INORG = ["SO4", "NO3", "NH4", "Cl", "Na", "MSA", "CO3", "Ca"]
ACCUM = [("N_100_1000", "log", 0.1), ("CCN_0.3", "log", 0.1), ("PM1", "log", 0.1),
         ("kappa_mean_gt50", "lin", 0.05), ("frac_N_rbc_gt100", "lin", 0.02),
         ("inorg_frac", "lin", 0.05), ("bc_frac", "lin", 0.01)]
QS = [1, 5, 25, 50, 75, 95, 99]
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
EX_ENS = 4            # ensemble of the example states (a test ensemble; release numbering)


def derived(d):
    d = d.copy()
    d["ccn03_frac"] = d["CCN_0.3"] / d["N_gt10"]
    d["inorg_frac"] = sum(d["M_" + s] for s in INORG) / d["M_tot"]
    d["bc_frac"] = d["M_BC"] / d["M_tot"]
    d["org_frac"] = sum(d["M_" + s] for s in ("OC", "ARO1", "ARO2", "ALK1", "OLE1", "API1", "API2",
                                             "LIM1", "LIM2")) / d["M_tot"]
    return d


def wq(x, w, qs):
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w[o].sum()
    return [float(x[o][min(np.searchsorted(c, q / 100), len(x) - 1)]) for q in qs]


# ---------------------------------------------------------------- 1. the release index
idx = derived(pd.read_parquet(f"{REL}/index.parquet"))
base = idx[idx.variant == "base"]
summ = {"n_states": len(idx),
        "by_variant_split": {f"{v}_{s}": int(n) for (v, s), n in idx.groupby(["variant", "split"]).size().items()},
        "by_class_base": base.groupby("regime").size().to_dict(),
        "by_class_all": idx.groupby("regime").size().to_dict(),
        "n_parcels_base": int(base.groupby(["ens", "pid"]).ngroups),
        "n_parcels_siblings": int(idx[idx.variant != "base"].groupby(["ens", "pid"]).ngroups),
        "n_particles_total": int(idx.n_particles.sum()),
        "n_particles_q": [float(v) for v in np.percentile(idx.n_particles, QS)],
        "n_particles_mean": float(idx.n_particles.mean()),
        "depth_q": [float(v) for v in np.percentile(base.depth, QS)],
        "depth_max": int(base.depth.max()),
        "pressure_q": [float(v) for v in np.percentile(base.pressure, QS)],
        "temperature_q": [float(v) for v in np.percentile(base.temperature, QS)],
        "rh_q": [float(v) for v in np.percentile(base.relative_humidity, QS)],
        "ens_sizes_base": base.groupby("ens").size().to_dict(),
        "qs": QS}
par = base.groupby(["ens", "pid"]).agg(life=("elapsed_time", "max"), nleg=("leg", "max"),
                                       ncls=("regime", "nunique"), nst=("state_id", "size"),
                                       pr=("parcel_regime", "first"))
summ["parcel_life_h_q"] = [float(v) for v in np.percentile(par.life / 3600, QS)]
summ["parcel_legs_q"] = [float(v) for v in np.percentile(par.nleg + 1, QS)]
summ["parcel_share_multi_class"] = float((par.ncls > 1).mean())
summ["parcel_states_q"] = [float(v) for v in np.percentile(par.nst, QS)]
summ["parcels_by_arrival_class"] = par.groupby("pr").size().to_dict()
summ["states_with_event"] = float((base.n_events > 0).mean())
summ["w_airmass_share_by_class"] = (base.groupby("regime").w_airmass.sum() / base.w_airmass.sum()).to_dict()
cols = ["N_gt10", "N_100_1000", "PM1", "M_tot", "CCN_0.3", "ccn03_frac", "Dg_num", "sigma_g_num",
        "kappa_mean_gt50", "kappa_std_gt50", "chi_species", "chi_hyg", "frac_N_bc_gt100",
        "frac_N_rbc_gt100", "frac_N_dust_gt200", "frac_N_salt_gt200", "inorg_frac", "org_frac",
        "bc_frac", "age_mean_h", "depth", "pressure", "temperature", "relative_humidity", "n_particles"]
rows = []
for cl, g in list(base.groupby("regime")) + [("all_airmass", base[base.w_airmass > 0])]:
    for c in cols:
        x = g[c].to_numpy(float)
        q = (wq(x, g.w_airmass.to_numpy(float), QS) if cl == "all_airmass"
             else [float(v) for v in np.nanpercentile(x, QS)])
        rows.append([cl, c, len(g)] + q)
pd.DataFrame(rows, columns=["class", "quantity", "n"] + [f"p{q}" for q in QS]).to_csv(
    f"{OUT}/library_ranges.csv", index=False, float_format="%.6g")
summ["depth_hist"] = np.bincount(np.minimum(base.depth.to_numpy(int), 130), minlength=131).tolist()

# siblings: differences from the base state of the same parcel and time. The release has no
# sibling states that are identical to their base state.
b = base.set_index("state_id")
SQ = [("PM1", "rel"), ("N_gt10", "rel"), ("CCN_0.3", "rel"), ("M_BC", "rel"), ("kappa_mean_gt50", "abs"),
      ("frac_N_bc_gt100", "abs"), ("chi_species", "abs"), ("chi_hyg", "abs"), ("kappa_std_gt50", "abs"),
      ("frac_N_rbc_gt100", "abs")]
sib = {}
for v in ("internal", "diverse"):
    s = idx[idx.variant == v]
    o = b.loc[s.sibling_of.values]
    for c, kind in SQ:
        d = s[c].to_numpy(float) - o[c].to_numpy(float)
        if kind == "rel":
            d = d / np.maximum(np.abs(o[c].to_numpy(float)), 1e-30)
        sib[f"{v}_{c}"] = d.astype(np.float32)
    sib[f"{v}_base_frac_N_bc_gt100"] = o["frac_N_bc_gt100"].to_numpy(np.float32)
    sib[f"{v}_class"] = s.regime.to_numpy(str)
# seed pairs ("twins" in the code): 5% of the parcels of ensemble 4 (run ensemble 304) repeated with another random seed
# (Monte Carlo noise)
tw = pd.read_csv(f"{SEED1}/diag_depth2.csv")
og = pd.read_csv(f"{ENS}/diag_depth2.csv")
for d in (tw, og):                                 # the same state: parcel, segment and output number
    d["key"] = d.file.str.extract(r"(/p\d{5}/s\d\d/out/[^/]*)$")[0]
m = tw.merge(og, on="key", suffixes=("", "_o"))
# like with like: the release siblings are end-of-segment states of parcels with particle
# emissions, from their first segment with emissions on. twin_* are the twin pairs restricted the
# same way; twinall_* are all twin pairs (all outputs, also parcels without emissions).
PAT = r"/p(\d{5})/s(\d\d)/out/seg_\d+_(\d{8})\.nc$"
seg_h = json.load(open(f"{ENS}/options.json"))["opts"]["seg_h"]
pk = m.key.str.extract(PAT).astype(int)
kend = og.file.str.extract(PAT).astype(int).groupby([0, 1])[2].max()
first = {p: pio.first_emitting_seg(f"{SEED1}/p{p:05d}", seg_h) for p in pk[0].unique()}
fe = pk[0].map(first).astype(float)
match = ((pk[2].to_numpy() == kend.loc[list(zip(pk[0], pk[1]))].to_numpy())
         & np.isfinite(fe.to_numpy()) & (pk[1].to_numpy() >= np.nan_to_num(fe.to_numpy(), nan=1e9)))
for c, kind in SQ:
    d = m[c].to_numpy(float) - m[c + "_o"].to_numpy(float)
    if kind == "rel":
        d = d / np.maximum(np.abs(m[c + "_o"].to_numpy(float)), 1e-30)
    sib[f"twinall_{c}"] = d.astype(np.float32)
    sib[f"twin_{c}"] = d[match].astype(np.float32)
summ["n_twin_pairs"] = int(match.sum())
summ["n_twin_pairs_all"] = len(m)
summ["n_twin_parcels_emitting"] = int(sum(v is not None for v in first.values()))
summ["n_twin_parcels"] = len(first)
# bulk-matched sibling pairs: PM1, number and BC mass each within the 90th percentile of the twin
p90t = {c: float(np.nanpercentile(np.abs(sib[f"twin_{c}"]), 90)) for c in ("PM1", "N_gt10", "M_BC")}
summ["bulk_match_p90"] = p90t
summ["sibling_bulk_matched"] = {}
for v in ("internal", "diverse"):
    bm = np.all([np.abs(sib[f"{v}_{c}"]) <= p90t[c] for c in p90t], axis=0)
    sib[f"{v}_bulk_matched"] = bm
    r = {"share": float(bm.mean()), "n": int(bm.sum())}
    for c, _ in SQ:
        a = np.abs(sib[f"{v}_{c}"][bm]); a = a[np.isfinite(a)]
        tt = np.abs(sib[f"twin_{c}"]); tt = tt[np.isfinite(tt)]
        r[c] = {"p90_abs": float(np.percentile(a, 90)), "p90_ratio_to_twin": float(np.percentile(a, 90) / np.percentile(tt, 90))}
    summ["sibling_bulk_matched"][v] = r
summ["n_siblings"] = {v: len(sib[f"{v}_PM1"]) for v in ("internal", "diverse")}
summ["n_siblings_free_troposphere"] = {v: int((sib[f"{v}_class"] == "free_troposphere").sum())
                                       for v in ("internal", "diverse")}
keep = {v: rng.choice(len(sib[f"{v}_PM1"]), 20000, replace=False) for v in ("internal", "diverse")}
np.savez_compressed(f"{OUT}/siblings.npz", quantities=[c for c, _ in SQ], kinds=[k for _, k in SQ],
                    **{k: (v[keep[k.split("_")[0]]] if not k.startswith(("twin_", "twinall_")) else v) for k, v in sib.items()})
sibq = {}
for k, v in sib.items():
    if v.dtype.kind == "f":
        a = np.abs(v[np.isfinite(v)])
        sibq[k] = {"median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90))}
summ["sibling_abs_diff"] = sibq


# ---------------------------------------------------------------- 2. example states
def read_state(row):
    with h5py.File(f"{REL}/{row.file}", "r") as f:
        s, n = int(f["states/particle_start"][row.row]), int(f["states/n_particles"][row.row])
        mass = f["particles/mass"][s:s + n].astype(float)
        num = f["particles/num_conc"][s:s + n].astype(float)
        names = [x.decode() for x in f["species/name"][:]]
        rho, kap = f["species/density"][:], f["species/kappa"][:]
    dry = [i for i, x in enumerate(names) if x != "H2O"]
    vol = mass[:, dry] / rho[dry]
    vd = vol.sum(1)
    out = {"d": (6 * vd / np.pi) ** (1 / 3), "num": num, "kappa": (vol * kap[dry]).sum(1) / vd,
           "f_bc": mass[:, names.index("BC")] / mass[:, dry].sum(1)}
    grp = {"inorg": INORG, "org": ["OC", "ARO1", "ARO2", "ALK1", "OLE1", "API1", "API2", "LIM1", "LIM2"],
           "dust": ["OIN"], "bc": ["BC"]}
    for g, sp in grp.items():
        out["f_" + g] = mass[:, [names.index(x) for x in sp]].sum(1) / mass[:, dry].sum(1)
    out["f_salt"] = mass[:, [names.index(x) for x in ("Na", "Cl")]].sum(1) / mass[:, dry].sum(1)
    return {k: v.astype(np.float32) for k, v in out.items()}


ex = {}
meta = []
feat = ["N_gt10", "PM1", "kappa_mean_gt50", "chi_species", "Dg_num", "frac_N_bc_gt100"]
for cl in ["urban", "polluted_continental", "forest", "biomass_burning", "dust", "marine", "polar",
           "free_troposphere"]:
    g = base[(base.regime == cl) & (base.ens == EX_ENS)]
    X = np.column_stack([np.log10(g[c]) if c in ("N_gt10", "PM1", "Dg_num") else g[c] for c in feat])
    z = (X - np.median(X, 0)) / (np.percentile(X, 75, 0) - np.percentile(X, 25, 0))
    r = g.iloc[int(np.argmin(np.abs(z).max(1)))]          # the state nearest the class medians
    for k, v in read_state(r).items():
        ex[f"{cl}__{k}"] = v
    meta.append({"key": cl, **{c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in
                               ["state_id", "regime", "depth", "elapsed_time", "pressure", "temperature",
                                "relative_humidity", "n_particles", "N_gt10", "PM1", "kappa_mean_gt50",
                                "chi_species", "frac_N_bc_gt100", "CCN_0.3"]}})
# a sibling triple: the forest state of ensemble EX_ENS whose difference in BC-containing
# fraction between the diverse and internal siblings is nearest the 90th percentile of all
# triples of the release; its percentile is written to the summary
si = idx[idx.variant == "internal"].set_index("sibling_of")
sd = idx[idx.variant == "diverse"].set_index("sibling_of")
common = si.index.intersection(sd.index)
dd = (sd.loc[common, "frac_N_bc_gt100"] - si.loc[common, "frac_N_bc_gt100"])
p90 = float(np.percentile(dd.abs(), 90))
bc = b.loc[common]
cand = common[((bc.regime == "forest") & (bc.ens == EX_ENS)).to_numpy()]
sid = str((dd[cand].abs() - p90).abs().idxmin())
summ["sibling_example"] = {"state_id": sid, "abs_diff_internal_diverse": float(abs(dd[sid])),
                           "percentile_of_triples": float((dd.abs() <= abs(dd[sid])).mean() * 100)}
for v, r in (("base", b.loc[sid]), ("internal", si.loc[sid]), ("diverse", sd.loc[sid])):
    r = r.copy()
    for k, val in read_state(r).items():
        ex[f"sib_{v}__{k}"] = val
    meta.append({"key": f"sib_{v}", "state_id": sid, "regime": r.regime,
                 **{c: float(r[c]) for c in ["PM1", "N_gt10", "M_BC", "frac_N_bc_gt100", "chi_species",
                                             "chi_hyg", "kappa_mean_gt50", "CCN_0.3", "bc_frac", "n_particles"]}})
np.savez_compressed(f"{OUT}/example_states.npz", meta=json.dumps(meta, default=str), **ex)

# ---------------------------------------------------------------- 3. the global model
def features(d):
    X = np.column_stack([np.log10(np.maximum(d[c].to_numpy(float), 1e-30)) if t == "log"
                         else d[c].to_numpy(float) for c, t, _ in ACCUM])
    ok = np.isfinite(X).all(1) & (d["N_gt10"].to_numpy() > 0) & (d["M_tot"].to_numpy() > 0)
    return X, ok


tol = np.array([t for _, _, t in ACCUM])
need = sorted({"N_gt10", "M_tot", "CCN_0.3", "M_BC", "N_100_1000", "PM1", "kappa_mean_gt50",
               "frac_N_rbc_gt100"} | {"M_" + s for s in INORG})
full = pd.read_parquet(FULL_INDEX, columns=need + ["variant", "ens", "pid", "regime", "k", "seg"])
summ["n_parcels_replayed"] = int(full[full.variant == "internal"].groupby(["ens", "pid"]).ngroups)
fb = full[full.variant == "base"].copy()
fb["inorg_frac"] = sum(fb["M_" + s] for s in INORG) / fb["M_tot"]
fb["bc_frac"] = fb["M_BC"] / fb["M_tot"]
XL, okL = features(fb)
XL = XL[okL]
mp = pd.read_csv(MODEL_CSV, comment="#")
mp["inorg_frac"] = sum(mp["M_" + s] for s in INORG) / mp["M_tot"]
mp["bc_frac"] = mp["M_BC"] / mp["M_tot"]
XM, okM = features(mp)
mp, XM = mp[okM].reset_index(drop=True), XM[okM]
w = mp.air_mass_kg.to_numpy(float)
dist = cKDTree(XL / tol).query(XM / tol, p=np.inf)[0]
summ["model"] = {"n_pools": len(mp), "n_lib_base_full": int(len(XL)),
                 "uncovered_2x_airmass": float(w[dist > 2].sum() / w.sum()),
                 "uncovered_1x_airmass": float(w[dist > 1].sum() / w.sum()),
                 "uncovered_2x_pools": float((dist > 2).mean()),
                 "n_part_median": float(mp.n_part.median()), "n_cells_median": float(mp.n_cells.median()),
                 "r_rms_median": float(mp.r_rms_km.median()), "z_max": float(mp.z_mid_agl_m.max()),
                 "snapshots": sorted(mp.time_utc.unique().tolist())}
# the same for the released (end-of-segment) states only
rel_b = base
XR, okR = features(rel_b)
distR = cKDTree(XR[okR] / tol).query(XM / tol, p=np.inf)[0]
summ["model"]["uncovered_2x_airmass_release_base"] = float(w[distR > 2].sum() / w.sum())
summ["model"]["uncovered_1x_airmass_release_base"] = float(w[distR > 1].sum() / w.sum())
XA, okA = features(idx)
distA = cKDTree(XA[okA] / tol).query(XM / tol, p=np.inf)[0]
summ["model"]["uncovered_2x_airmass_release_all"] = float(w[distA > 2].sum() / w.sum())
summ["model"]["uncovered_1x_airmass_release_all"] = float(w[distA > 1].sum() / w.sum())
np.savez_compressed(
    f"{OUT}/global_model.npz", lat=mp.lat_deg.to_numpy(np.float32), lon=mp.lon_deg.to_numpy(np.float32),
    z=mp.z_mid_agl_m.to_numpy(np.float32), air_mass=w.astype(np.float32), dist=dist.astype(np.float32),
    dist_release=distA.astype(np.float32), surface=mp.surface.to_numpy(str),
    **{c: XM[:, i].astype(np.float32) for i, (c, _, _) in enumerate(ACCUM)})
# a thin sample of the library in the same descriptors, for the scatter panel
j = rng.choice(len(XL), 30000, replace=False)
np.savez_compressed(f"{OUT}/global_model_lib.npz", **{c: XL[j, i].astype(np.float32) for i, (c, _, _) in enumerate(ACCUM)})

# ---------------------------------------------------------------- 4. classes and trajectories
M = np.load(f"{TRAJ}/maps_0p25.npz")
lat, lon = M["lat"][::2], M["lon"][::2]
ci = np.load(f"{TRAJ}/era5/ci.npy", mmap_mode="r")
t = np.load(f"{TRAJ}/era5/time.npy")
lat1 = np.load(f"{TRAJ}/era5/lat1.npy")
maps = {}
for month in (1, 7):
    h = (pd.Timestamp(2022, month, 15) - pd.Timestamp(1959, 1, 1)) / pd.Timedelta("1h")
    c1 = np.nan_to_num(np.array(ci[int(np.argmin(np.abs(t - h)))]))           # (lon, lat), 1 degree
    jj = np.clip(np.rint(lat - lat1[0]).astype(int), 0, len(lat1) - 1)
    ii = np.rint(lon).astype(int) % c1.shape[0]
    sea_ice = c1[np.ix_(ii, jj)].T
    L2 = np.broadcast_to(lat[:, None], (len(lat), len(lon)))
    maps[month] = tc.classify(np.ones(L2.shape, bool), L2, M["ocean"][::2, ::2].astype(bool), sea_ice,
                              M["ice_sheet"][::2, ::2].astype(bool), M["dist_land"][::2, ::2],
                              M["ship_nox"][::2, ::2], M["nox"][::2, ::2], M["fire_bc"][month - 1][::2, ::2],
                              M["bare"][::2, ::2])
T = np.load(f"{TRAJ}/traj_run_2022.npz")
cls, wt = T["cls"], T["weight"].astype(float)
names = [str(x) for x in T["classes"]]
share = np.array([(wt[:, None] * (cls == i)).sum() for i in range(len(names))])
summ["traj"] = {"classes": names, "airmass_share": (share / share.sum()).tolist(),
                "n_traj": int(cls.shape[0]), "n_points": int(cls.shape[1]), "out_h": int(T["out_h"])}
ft = names.index("free_troposphere")
bl = share.copy(); bl[ft] = 0
summ["traj"]["bl_share"] = (bl / bl.sum()).tolist()
nd = np.array([len(np.unique(r)) for r in cls[:20000]])
summ["traj"]["share_ge3_classes"] = float((nd >= 3).mean())
summ["traj"]["share_one_class"] = float((nd == 1).mean())
tl, to, tm = T["lat"], T["lon"], T["arr_month"]


def pick(must, box, month):
    ok = np.ones(len(cls), bool)
    for c in must:
        ok &= (cls == names.index(c)).sum(1) >= 6
    la, lo = tl[:, -1], to[:, -1]
    lo = np.where(lo > 180, lo - 360, lo)
    ok &= (la > box[0]) & (la < box[1]) & (lo > box[2]) & (lo < box[3]) & np.isin(tm, month)
    span = np.abs(np.diff(np.unwrap(np.deg2rad(to), axis=1), axis=1)).sum(1)
    k = np.flatnonzero(ok)
    return int(k[np.argmax(span[k])]) if len(k) else -1


picks = {"a": pick(["polluted_continental", "marine", "free_troposphere"], (35, 60, -50, -10), (6, 7, 8)),
         "b": pick(["dust", "biomass_burning"], (-5, 20, -20, 30), (12, 1, 2)),
         "c": pick(["marine", "polar"], (-75, -50, -180, 180), (6, 7, 8)),
         "d": pick(["forest", "biomass_burning", "marine"], (-25, 5, -40, 15), (7, 8, 9))}
summ["traj"]["examples"] = picks
np.savez_compressed(f"{OUT}/class_map.npz", lat=lat, lon=lon, map_jan=maps[1], map_jul=maps[7],
                    classes=names, **{f"traj_{k}_{q}": np.asarray(T[q][i]) for k, i in picks.items() if i >= 0
                                      for q in ("lat", "lon", "cls", "p")},
                    **{f"traj_{k}_month": int(tm[i]) for k, i in picks.items() if i >= 0})
json.dump(summ, open(f"{OUT}/library_summary.json", "w"), indent=1, default=str)
print("done", os.listdir(OUT))
