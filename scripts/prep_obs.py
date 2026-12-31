"""Reduce the comparison with observations to the small files the figures need.

Reads, from scenlib.paths.OBS (files that are too large for the repository):
    atom.npz       ATom one-minute samples, reduced by scenlib.obs_atom
    arm.npz        ARM site-hours (Andrews et al., 2025), reduced by scenlib.obs_arm
    lib_atom.npz   38,022 library states with the same quantities (scenlib.obs_atom lib)
    urban_plume.npz  500 states of the urban-plume library of Gasparik et al. (2020), same quantities
    release_obs.npz  the same quantities for all 366,722 states of the release
                   (prep_release_obs.py)
and ../data/observed_values.csv (published values). Writes to OUT
(python scripts/prep_obs.py [OUT]; default: data/):
    coverage_obs.csv, old_new.npz, biases.npz, published_values.csv
The coverage test is that of scenlib.obs_atom and scenlib.obs_arm, and it uses all
states of the release. Statistics over the release (biases, percentiles of published values,
random draws) use the base states only: a sibling is stored only where it differs from its base
state, so the siblings are not a random sample and would bias the air-mass-weighted statistics.
"""
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from scenlib import paths  # noqa: E402
from scenlib.obs_arm import SITES  # noqa: E402
from scenlib.obs_atom import BANDS, REMOTE, TOL, _smooth, _tx, _wq, rbc_mean_core_mass, two_mode_dip  # noqa: E402
from scenlib.obs_lit import ENV, QMAP, UNIT_FIX  # noqa: E402

IN = paths.OBS
DATA = os.path.join(HERE, "..", "data")
OUT = sys.argv[1] if len(sys.argv) > 1 else DATA
ATOM_KEYS = ["N_ait", "N_acc", "ccn01_acc", "kappa_nr_ams", "f_dust", "f_salt", "dip"]
ARM_TOL = {"N_ait": TOL["N_ait"], "N_acc500": TOL["N_acc"], "ccn0.2_acc": 0.1, "org_frac_nr": 0.1,
           "dip": TOL["dip"]}
QGRID = np.linspace(0.01, 0.99, 99)
rng = np.random.default_rng(0)
# Shares of the air-mass classes in the area of 4 by 4 degrees around the continental sites, from the class
# maps at 0.25 degrees (scenlib.traj_classes). The rest is water.
AREA = {"SGP": {"polluted_continental": 0.60, "forest": 0.37, "biomass_burning": 0.02, "urban": 0.01},
        "COR": {"polluted_continental": 0.44, "forest": 0.52, "biomass_burning": 0.02},
        "MAO": {"polluted_continental": 0.02, "forest": 0.96}}


def meta(path):
    L = np.load(os.path.join(IN, path))
    return pd.read_json(io.StringIO(str(L["meta"]))), L


def mat(d, tol):
    X = np.column_stack([_tx(k, d[k].values.astype(float)) / t for k, t in tol.items()])
    return X[np.isfinite(X).all(1)]


def cover(obs, lib, tol):
    A, B = mat(obs, tol), mat(lib, tol)
    if not len(A) or not len(B):
        return np.nan, np.nan, len(A), len(B)
    dist = cKDTree(B).query(A, p=np.inf)[0]
    return float((dist <= 1).mean()), float((dist <= 2).mean()), len(A), len(B)


def yardstick(obs, lib, tol, km=1000.0, draws=20):
    """References for the coverage of the ATom samples obs: the share with another ATom sample of the same
    pressure range within the tolerance and twice the tolerance that was taken more than km away, and the
    shares for as many random base states of the library as there are samples (mean over the draws), from
    all classes and from the remote classes."""
    ok = np.isfinite(np.column_stack([_tx(k, obs[k].values.astype(float)) for k in tol])).all(1)
    A, B = mat(obs, tol), mat(lib, tol)
    la, lo = np.radians(obs.lat.values[ok]), np.radians(obs.lon.values[ok])
    P = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    far = 6371.0 * np.arccos(np.clip(P @ P.T, -1, 1)) > km
    d = np.where(far, np.abs(A[:, None] - A[None]).max(-1), np.inf).min(1)
    g = np.random.default_rng(1)                      # its own generator, so that the other draws do not change
    draw = lambda M: [cKDTree(M[g.choice(len(M), len(A), replace=False)]).query(A, p=np.inf)[0] for _ in range(draws)]
    e, er = draw(B), draw(mat(lib[lib.regime.isin(REMOTE)], tol))
    return {"atomfar1": (d <= 1).mean(), "atomfar2": (d <= 2).mean(), "n_atomfar": int(np.median(far.sum(1))),
            "relsame1": np.mean([(x <= 1).mean() for x in e]), "relsame2": np.mean([(x <= 2).mean() for x in e]),
            "relsamerem1": np.mean([(x <= 1).mean() for x in er]), "relsamerem2": np.mean([(x <= 2).mean() for x in er])}


new, Lnew = meta("lib_atom.npz")
old, Lold = meta("urban_plume.npz")
new["p_draw"] = new.w / new.w_airmass.where(new.w_airmass > 0, 1.0)
old["p_draw"] = 1.0
R = np.load(os.path.join(IN, "release_obs.npz"))
# end-of-segment states (those in the release), by their state id ENS_VARIANT_PID_SEG_K; the release
# numbers the library's run ensembles 301-316 as 1-16 (scenlib.release.ENS_OFFSET)
_p = new.file.str.extract(r"/ens(\d+)/p(\d{5})/s(\d\d)/out/seg_\d+_(\d{8})\.nc$").astype(int)
new["end"] = ((_p[0] - 300).astype(str) + "_base_" + _p[1].astype(str) + "_" + _p[2].astype(str) + "_"
              + _p[3].astype(str)).isin(set(R["state_id"]))
rel = pd.DataFrame({k: R[k] for k in R.files})
rel["w"] = rel.w_airmass.where(rel.w_airmass > 0)           # air-mass weight; none for the fresh-plume stratum
o = dict(np.load(os.path.join(IN, "atom.npz")))
atom = pd.DataFrame({k: v for k, v in o.items() if v.ndim == 1 and len(v) == len(o["pressure"])})
# 1020 samples without a CCN concentration all have the same kappa of 0.5377472. They are not in the
# coverage tests, which need CCN, and they are left out of the kappa statistics.
KAPPA_REPEATED = 0.5377472
_rep = np.isclose(atom.kappa_nr, KAPPA_REPEATED, rtol=0, atol=1e-6)
assert atom.ccn01_acc[_rep].isna().all()
atom.loc[_rep, "kappa_nr"] = np.nan
atom["kappa_nr_ams"] = atom.kappa_nr
atom["w"] = 1.0
arm, Larm = meta("arm.npz")
arm["w"] = 1.0
# the depth of the minimum between two modes, for the files that were reduced before it existed
for d, L in ((atom, o), (arm, Larm), (old, Lold), (new, Lnew)):
    if "dip2" not in d:
        d["dip2"] = [two_mode_dip(y, L["dmid"]) for y in L["dndlog"]]
for d in (arm, new, old, rel):
    d["ccn0.2_acc"] = d["CCN_0.2"] / d.N_acc500
    d["ait_acc"] = d.N_ait / d.N_acc500

# ---------------------------------------------------------------- coverage
rows = []


def report(name, kind, obs, lib_new, lib_old, tol, match=None, lib_rel=None, classes=None):
    r = {"set": name, "kind": kind, "descriptors": " ".join(tol)}
    r["rel1"], r["rel2"], _, r["n_rel"] = cover(obs, lib_rel, tol)
    r["relbase1"], r["relbase2"], _, r["n_relbase"] = cover(obs, lib_rel[lib_rel.variant == "base"], tol)
    tr = lib_rel[lib_rel.split == "train"]
    r["reltrain1"], r["reltrain2"], _, _ = cover(obs, tr, tol)
    if classes is not None:
        r["relmatch1"], r["relmatch2"], _, r["n_relmatch"] = cover(obs, lib_rel[lib_rel.regime.isin(classes)], tol)
    if len(lib_old):
        rb = lib_rel[lib_rel.variant == "base"]
        res = [cover(obs, rb.sample(len(lib_old), random_state=int(rng.integers(1 << 31))), tol)
               for _ in range(20)]
        r["rel500_1"], r["rel500_2"] = np.mean([x[0] for x in res]), np.mean([x[1] for x in res])
        r["rel500_2_min"], r["rel500_2_max"] = np.min([x[1] for x in res]), np.max([x[1] for x in res])
    # which descriptor is out of tolerance at the nearest state of the release
    A, Bm = mat(obs, tol), mat(lib_rel, tol)
    nn = cKDTree(Bm).query(A, p=np.inf)[1]
    r["out_at_nearest"] = " ".join(f"{k}:{v:.2f}" for k, v in zip(tol, (np.abs(A - Bm[nn]) > 1).mean(0)))
    r["new1"], r["new2"], r["n_obs"], r["n_new"] = cover(obs, lib_new, tol)
    e = lib_new[lib_new.end]
    r["end1"], r["end2"], _, r["n_end"] = cover(obs, e, tol)
    h = [cover(obs, lib_new.sample(len(e), random_state=int(rng.integers(1 << 31))), tol) for _ in range(10)]
    r["half1"], r["half2"] = np.mean([x[0] for x in h]), np.mean([x[1] for x in h])
    if match is not None:
        r["match1"], r["match2"], _, r["n_match"] = cover(obs, match, tol)
    r["old1"], r["old2"], _, r["n_old"] = cover(obs, lib_old, tol)
    if len(lib_old) and len(lib_new) > len(lib_old):
        res = [cover(obs, lib_new.sample(len(lib_old), weights=lib_new.p_draw,
                                         random_state=int(rng.integers(1 << 31))), tol) for _ in range(20)]
        r["new500_1"], r["new500_2"] = np.mean([x[0] for x in res]), np.mean([x[1] for x in res])
        r["new500_2_sd"] = np.std([x[1] for x in res])
    rows.append(r)


for (bname, plo, phi), lab in zip(BANDS, ["ATom, > 900 hPa", "ATom, 750-900 hPa", "ATom, 650-750 hPa"]):
    sel = lambda d: d[(d.pressure > plo) & (d.pressure <= phi)]
    report(lab, "ATom", sel(atom), sel(new), sel(old), {k: TOL[k] for k in ATOM_KEYS}, lib_rel=sel(rel))
    rows[-1].update(yardstick(sel(atom), sel(rel[rel.variant == "base"]), {k: TOL[k] for k in ATOM_KEYS}))
for site, (desc, classes, (plo, phi)) in SITES.items():
    sel = lambda d: d[(d.pressure > plo * 100) & (d.pressure <= phi * 100)]
    os_ = arm[arm.site == site]
    ks = {k: t for k, t in ARM_TOL.items() if k in os_ and os_[k].notna().mean() > 0.2}
    ln = sel(new)
    report(site, "ARM", os_, ln, sel(old), ks, match=ln[ln.regime.isin(classes)], lib_rel=sel(rel), classes=classes)
    rows[-1]["description"] = desc
    rows[-1]["classes"] = " ".join(classes)
    rows[-1]["p_window"] = f"{plo}-{phi}"
pd.DataFrame(rows).to_csv(os.path.join(OUT, "coverage_obs.csv"), index=False, float_format="%.4f")

# ---------------------------------------------------------------- old and new in descriptor space
bl = lambda d: d[d.pressure > 900e2]
nb = bl(rel[rel.variant == "base"])
samp = nb.sample(4000, random_state=1)
keys = ["N_ait", "N_acc", "ccn01_acc", "kappa_nr_ams", "dip", "f_salt", "f_dust"]
np.savez_compressed(os.path.join(OUT, "old_new.npz"), keys=keys,
                    atom=bl(atom)[keys].to_numpy(np.float32), old=old[keys].to_numpy(np.float32),
                    new=samp[keys].to_numpy(np.float32),
                    sgp=arm[arm.site == "SGP"].sample(4000, random_state=1)[["N_ait", "N_acc500"]].to_numpy(np.float32),
                    old_arm=old[["N_ait", "N_acc500"]].to_numpy(np.float32),
                    new_arm=samp[["N_ait", "N_acc500"]].to_numpy(np.float32))

# ---------------------------------------------------------------- biases
m_core = rbc_mean_core_mass(100e-9, 1.6)


def anymin(S, dmid, lo=15e-9, hi=400e-9):
    """Depth of the deepest minimum between any two maxima in [lo, hi] (1 if there is none)."""
    out = []
    for y in S:
        y = _smooth(np.nan_to_num(y), dmid)[(dmid >= lo) & (dmid <= hi)]
        if y.max() <= 0:
            out.append(np.nan)
            continue
        left, right = np.maximum.accumulate(y)[:-2], np.maximum.accumulate(y[::-1])[::-1][2:]
        side = np.minimum(left, right)
        out.append(min(1.0, np.where(side > 0, y[1:-1] / np.where(side > 0, side, 1.0), 1.0).min()))
    return np.array(out)


rel = rel[rel.variant == "base"].reset_index(drop=True)       # base states only, from here on
for d in (atom, new, rel):
    d["f_rbc"] = d.bc_sp2 * 1e-12 / m_core / (d.N_acc * 1e6)
B = {"qgrid": QGRID, "dmid": o["dmid"]}


def wquant_spec(S, w):
    out = np.full((3, S.shape[1]), np.nan)
    for j in range(S.shape[1]):
        out[:, j] = _wq(S[:, j], w, (0.25, 0.5, 0.75))
    return out


for i, (bname, plo, phi) in enumerate(BANDS):
    ia = ((atom.pressure > plo) & (atom.pressure <= phi)).values
    il = ((new.pressure > plo) & (new.pressure <= phi)).values
    ir = il & new.regime.isin(REMOTE).values
    B[f"spec_atom_{i}"] = np.nanpercentile(o["dndlog"][ia], [25, 50, 75], axis=0)
    B[f"spec_lib_{i}"] = wquant_spec(Lnew["dndlog"][il], new.w.values[il])
    B[f"spec_librem_{i}"] = wquant_spec(Lnew["dndlog"][ir], new.w.values[ir])
    for q in ("dip", "dip2", "f_rbc", "bc_sp2", "kappa_nr_ams", "f_salt", "f_dust", "f_bb", "f_so", "N_ait", "N_acc",
              "ccn01_acc", "org_frac_nr", "nr_mass"):
        B[f"q_{q}_atom_{i}"] = _wq(atom.loc[ia, q].values.astype(float), atom.w.values[ia], QGRID)
        B[f"q_{q}_lib_{i}"] = _wq(new.loc[il, q].values.astype(float), new.w.values[il], QGRID)
        B[f"q_{q}_librem_{i}"] = _wq(new.loc[ir, q].values.astype(float), new.w.values[ir], QGRID)
    jl = ((rel.pressure > plo) & (rel.pressure <= phi)).values
    jr = jl & rel.regime.isin(REMOTE).values
    for q in ("dip", "dip2", "f_rbc", "f_rbc_true", "bc_sp2", "kappa_nr_ams", "f_salt", "f_dust", "N_ait", "N_acc",
              "ccn01_acc", "org_frac_nr", "nr_mass"):
        B[f"q_{q}_rel_{i}"] = _wq(rel.loc[jl, q].values.astype(float), rel.w.values[jl], QGRID)
        B[f"q_{q}_relrem_{i}"] = _wq(rel.loc[jr, q].values.astype(float), rel.w.values[jr], QGRID)
    wpos = lambda d, m: m & d.f_bb.notna().values & (d.w.values > 0)
    wshare = lambda d, m: float(d.w.values[wpos(d, m) & (d.f_bb > 0.2).values].sum() / d.w.values[wpos(d, m)].sum())
    B[f"share_f_bb_{i}"] = [wshare(atom, ia), wshare(new, il), wshare(new, ir)]   # ATom, library sample, its remote classes
    # sensitivity of the bimodal share: every minimum between two maxima, however small the lower one
    da, dl = anymin(o["dndlog"][ia], o["dmid"]), anymin(Lnew["dndlog"][il], Lnew["dmid"])
    wl = np.where(np.isfinite(dl) & (new.w.values[il] > 0), new.w.values[il], 0.0)
    B[f"share_anymin_{i}"] = [float(np.mean(da[np.isfinite(da)] < 0.7)), float(np.average(dl < 0.7, weights=wl))]
    B[f"q_co_atom_{i}"] = _wq(atom.loc[ia, "co"].values.astype(float), atom.w.values[ia], QGRID)
    B[f"q_f_rbc_true_lib_{i}"] = _wq(new.loc[il, "f_rbc_true"].values.astype(float), new.w.values[il], QGRID)
    B[f"q_f_rbc_true_librem_{i}"] = _wq(new.loc[ir, "f_rbc_true"].values.astype(float), new.w.values[ir], QGRID)
sites = []
for site, (desc, classes, (plo, phi)) in SITES.items():
    os_ = arm[arm.site == site]
    inp = (new.pressure > plo * 100) & (new.pressure <= phi * 100)
    lm = new[inp & new.regime.isin(classes)]
    sites.append(site)
    for q in ("dip", "dip2", "nr_mass", "ait_acc", "bc_frac_pm1", "org_frac_nr", "N_ait", "N_acc500", "kappa_ccn02",
              "ccn0.2_acc"):
        B[f"q_{q}_arm_{site}"] = _wq(os_[q].values.astype(float), os_.w.values, QGRID)
        B[f"q_{q}_lib_{site}"] = _wq(lm[q].values.astype(float), lm.w.values, QGRID)
    rm = rel[(rel.pressure > plo * 100) & (rel.pressure <= phi * 100) & rel.regime.isin(classes)]
    for q in ("dip", "dip2", "nr_mass", "ait_acc", "bc_frac_pm1", "org_frac_nr", "N_ait", "N_acc500", "kappa_ccn02",
              "ccn0.2_acc"):
        B[f"q_{q}_rel_{site}"] = _wq(rm[q].values.astype(float), rm.w.values, QGRID)
    if site in AREA:                        # the classes in the shares of the area around the site
        am = rel[(rel.pressure > plo * 100) & (rel.pressure <= phi * 100) & rel.regime.isin(AREA[site]) & (rel.w > 0)]
        aw = (am.w * am.regime.map(pd.Series(AREA[site]) / am.groupby("regime").w.sum())).values
        for q in ("dip2", "nr_mass", "ait_acc", "bc_frac_pm1", "N_ait", "N_acc500"):
            B[f"q_{q}_area_{site}"] = _wq(am[q].values.astype(float), aw, QGRID)
        B[f"share_ait_gt_acc_{site}"] = [float((os_.ait_acc > 1).sum() / os_.ait_acc.notna().sum()),
                                         float(aw[(am.ait_acc > 1).values].sum() / aw.sum())]
    i_arm = np.flatnonzero((arm.site == site).values)
    B[f"spec_arm_{site}"] = np.nanpercentile(Larm["dndlog"][i_arm], [25, 50, 75], axis=0)
    B[f"spec_lib_{site}"] = wquant_spec(Lnew["dndlog"][lm.index.values], lm.w.values)
# the non-refractory kappa: the upper end of the library and the ATom samples above it
hi = atom[atom.kappa_nr > 0.65]
B["kappa_nr_hi"] = [rel.kappa_nr_ams.max(), (atom.kappa_nr > 0.65).sum() / atom.kappa_nr.notna().sum(),
                    hi.so4_frac_nr.median(), hi.org_frac_nr.median(), atom.kappa_nr.max()]
B["sites"] = sites
B["n_kappa_repeated"] = int(_rep.sum())
# replays of 64 parcels with forest legs with the surface term of the particle deposition reduced tenfold
dep = pd.read_csv(os.path.join(DATA, "experiments", "forest_aitken", "deposition.csv"))
for key, col in (("orig", "orig"), ("low", "eps03")):
    for q in ("N_ait", "N_acc"):
        B[f"q_{q}_dep_{key}"] = _wq(dep[f"{col}_{q}"].values.astype(float), dep.w.values, QGRID)
B["dmid_arm"] = Larm["dmid"]
# median size distributions of the library by class (for the figure of the library's contents)
cls = sorted(new.regime.unique())
B["classes"] = cls
for c in cls:
    B[f"spec_class_{c}"] = np.nanpercentile(Lnew["dndlog"][(new.regime == c).values], [25, 50, 75], axis=0)
np.savez_compressed(os.path.join(OUT, "biases.npz"), **{k: np.asarray(v) for k, v in B.items()})

# ---------------------------------------------------------------- published values
t = pd.read_csv(os.path.join(DATA, "observed_values.csv"))
new = rel                                   # the published values are placed in the release
new["N100_over_Ntot"] = new.N100 / new.N_tot10
res = []
for q, (colname, fac) in QMAP.items():
    for _, row in t[t.quantity == q].iterrows():
        if "model" in f"{row.site_or_campaign} {row.definition}".lower():
            continue
        classes, (plo, phi) = ENV.get(row.environment, (tuple(new.regime.unique()), (650, 1100)))
        sub = new[new.regime.isin(classes) & (new.pressure > plo * 100) & (new.pressure <= phi * 100)]
        x = sub[colname].values.astype(float) * fac
        val = float(row.value)
        if str(row.units).strip() == "percent" and fac == 1.0:
            val *= UNIT_FIX["percent"]
        qs = _wq(x, sub.w.values, (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99))
        if not np.isfinite(qs[0]):
            continue
        ok = np.isfinite(x) & (sub.w.values > 0)
        rank = float(sub.w.values[ok & (x <= val)].sum() / sub.w.values[ok].sum())
        verdict = "in" if qs[1] <= val <= qs[5] else "tail" if qs[0] <= val <= qs[6] else "outside"
        res.append([q, row.environment, row.site_or_campaign, row.statistic, val, rank, verdict] + qs
                   + [row.source])
pd.DataFrame(res, columns=["quantity", "environment", "site", "statistic", "value", "rank", "verdict", "p1",
                           "p5", "p25", "p50", "p75", "p95", "p99", "source"]).to_csv(
    os.path.join(OUT, "published_values.csv"), index=False, float_format="%.5g")
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).drop(columns=["descriptors", "description", "classes"]).round(3).T.to_string())
v = pd.DataFrame(res)[6].value_counts()
print(v.to_dict(), len(res))
