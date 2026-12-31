"""Benchmark the library against the harmonized ARM surface aerosol dataset (Andrews et al.
2025, Sci. Data 12:937, doi:10.1038/s41597-025-04931-y; data: doi:10.6084/m9.figshare.27913806, CC0).

Hourly SMPS size distributions (about 10-500 nm), CCN at harmonized supersaturations
(column A) with the CCN-derived kappa, and ACSM composition with PSAP-derived BC, all at STP,
at ten ARM sites. Each site is compared with the library states of the matching kinds of air
and pressure (see SITES).

    python -m scenlib.obs_arm arm DATA_DIR --out arm.npz      # reduce (DATA_DIR: .../andrews2025/data)
    python -m scenlib.obs_arm compare arm.npz lib_atom.npz    # tables (library from scenlib.obs_atom lib)

Quantities, as in scenlib.obs_atom: N_ait (12-80 nm), N_acc500 (80-500 nm, the SMPS top),
CCN at 0.1/0.2/0.4/1.0% and their ratios to N_acc500 and to N_ait + N_acc500, kappa_ccn02,
org_frac_nr, so4_frac_nr, no3_frac_nr (of the ACSM non-refractory mass), bc_frac_pm1
(BC / (ACSM + BC)), nr_mass, dip (Hoppel minimum).
"""
import argparse
import glob
import io
import os

import numpy as np

from .obs_atom import TOL, _tx, _wq, hoppel_dip, two_mode_dip

# site: (description, library classes, library pressure window in hPa)
CONT = ("polluted_continental", "forest", "dust", "biomass_burning", "urban", "fresh_plume")
SITES = {
    "SGP": ("Southern Great Plains, rural Oklahoma", CONT, (900, 1100)),
    "ENA": ("Eastern North Atlantic, Azores", ("marine", "coastal_shipping"), (900, 1100)),
    "ASI": ("Ascension Island, remote S Atlantic, BB plumes", ("marine", "biomass_burning"), (900, 1100)),
    "MAO": ("Manacapuru, Amazon", ("forest", "biomass_burning"), (900, 1100)),
    "MOS": ("MOSAiC, central Arctic ice", ("polar",), (900, 1100)),
    "ANX": ("Andenes, Norwegian coast (COMBLE)", ("polar", "marine", "coastal_shipping"), (900, 1100)),
    "COR": ("Cordoba hills, Argentina (CACTI)", CONT, (800, 950)),
    "GUC": ("Gothic, Colorado Rockies, 2.9 km (SAIL)", CONT + ("free_troposphere",), (650, 800)),
    "SBS_cp": ("Colorado Rockies (SPLASH), crest", CONT + ("free_troposphere",), (650, 800)),
    "SBS_spl": ("Colorado Rockies (SPLASH), valley", CONT + ("free_troposphere",), (650, 850)),
}
SS = (0.1, 0.2, 0.4, 1.0)


def _read(pattern):
    import pandas as pd
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f, skipinitialspace=True) for f in fs], ignore_index=True)
    d["Start_date"] = pd.to_datetime(d["Start_date"])
    return d


def arm(a):
    import pandas as pd
    rows, spectra = [], []
    dgrid = None
    for site in SITES:
        sm = _read(os.path.join(a.data, "SMPS", "SMPS_new", f"{site}_smps_hour*.csv"))
        if sm is None:
            continue
        bins = [c for c in sm.columns if c.startswith("D_")]
        dmid = np.array([float(c[2:].replace("_", ".")) for c in bins]) * 1e-9
        if dgrid is None:
            dgrid = dmid
        lg = np.log10(dmid)
        mid = (lg[1:] + lg[:-1]) / 2
        dlog = np.diff(np.concatenate([[2 * lg[0] - mid[0]], mid, [2 * lg[-1] - mid[-1]]]))
        X = sm[bins].to_numpy(float)
        good = (sm.Qc_CPC_SMPS != 1) & np.isfinite(X[:, (dmid >= 15e-9) & (dmid <= 300e-9)]).all(1)
        sm, X = sm[good].reset_index(drop=True), X[good.values]
        Xz = np.nan_to_num(X)
        r = pd.DataFrame(dict(time=sm.Start_date, site=site))
        r["N_ait"] = (Xz * dlog)[:, (dmid >= 12e-9) & (dmid < 80e-9)].sum(1)
        r["N_acc500"] = (Xz * dlog)[:, (dmid >= 80e-9) & (dmid < 500e-9)].sum(1)
        # undefined where the scan stops short of 450 nm (the SPLASH SMPS tops out near 350 nm)
        r.loc[~np.isfinite(X[:, (dmid >= 300e-9) & (dmid < 450e-9)]).all(1), "N_acc500"] = np.nan
        r["dip"] = [hoppel_dip(x, dmid) for x in X]
        r["dip2"] = [two_mode_dip(x, dmid) for x in X]
        if not len(r):
            continue
        # CCN, hourly means per harmonized supersaturation
        cc = _read(os.path.join(a.data, "CCN_colA", "CCN_colA_new", f"{site}_ccn_cola*.csv"))
        if cc is not None:
            bad = (cc.get("Qc_column_AB") == 1) | (cc.get("Qc_CCN04_N80_A") == 1) | (cc.get("Qc_CCN1_N30_A") == 1)
            cc = cc[~bad]
            cc["hour"] = cc.Start_date.dt.floor("h")
            for s in SS:
                c = cc[np.isclose(cc.SS_harmonized_A, s)].groupby("hour")
                r[f"CCN_{s:g}"] = r.time.map(c.N_CCN_har_STP_A.mean())
                if s == 0.2:
                    r["kappa_ccn02"] = r.time.map(c.Kappa_A.mean())
        ac = _read(os.path.join(a.data, "ACSM", "ACSM_final", f"{site}_acsm*.csv"))
        if ac is not None:
            ac = ac[ac.Qc_ACSM_SMPS != 1].set_index("Start_date")
            nr = ac[["Mass_organics_STP", "Mass_sulfate_STP", "Mass_ammonium_STP",
                     "Mass_nitrate_STP"]].sum(1, min_count=4)
            nr = nr.where(nr > 0.05)       # below about 0.05 ug m-3 the fractions are noise
            r["nr_mass"] = r.time.map(nr)
            r["org_frac_nr"] = r.time.map(ac.Mass_organics_STP / nr)
            r["so4_frac_nr"] = r.time.map(ac.Mass_sulfate_STP / nr)
            r["no3_frac_nr"] = r.time.map(ac.Mass_nitrate_STP / nr)
            r["bc_frac_pm1"] = r.time.map(ac.Mass_BC_PSAP_STP / (nr + ac.Mass_BC_PSAP_STP))
        rows.append(r)
        # spectra on the first site's grid
        spectra.append(np.array([np.interp(np.log10(dgrid), lg, x, left=np.nan, right=np.nan) for x in X]))
        print(f"{site}: {len(r)} hours; CCN {r.get('CCN_0.2', pd.Series()).notna().sum()}, "
              f"ACSM {r.get('org_frac_nr', pd.Series()).notna().sum()}")
    df = pd.concat(rows, ignore_index=True)
    df["time"] = df.time.astype(str)
    np.savez_compressed(a.out, meta=df.to_json(orient="records"), dndlog=np.concatenate(spectra),
                        dmid=dgrid)
    print(f"wrote {a.out}: {len(df)} site-hours")


def compare(a):
    import pandas as pd
    from scipy.spatial import cKDTree
    ob = pd.read_json(io.StringIO(str(np.load(a.arm)["meta"])))
    lb = pd.read_json(io.StringIO(str(np.load(a.lib)["meta"])))
    for d in (ob, lb):
        fine = d.N_ait + d.N_acc500
        for s in SS:
            if f"CCN_{s:g}" in d:
                d[f"ccn{s:g}_acc"] = d[f"CCN_{s:g}"] / d.N_acc500
                d[f"ccn{s:g}_fine"] = d[f"CCN_{s:g}"] / fine
    ob["w"] = 1.0
    cols = ["N_ait", "N_acc500", "ccn0.2_acc", "ccn1_fine", "kappa_ccn02", "org_frac_nr",
            "so4_frac_nr", "no3_frac_nr", "bc_frac_pm1", "nr_mass", "dip"]
    tol = dict(N_ait=TOL["N_ait"], N_acc500=TOL["N_acc"], **{"ccn0.2_acc": 0.1},
               org_frac_nr=0.1, dip=TOL["dip"])
    print(f"ARM (Andrews et al. 2025): {len(ob)} site-hours; library: {len(lb)} states")
    for site, (desc, classes, (plo, phi)) in SITES.items():
        o = ob[ob.site == site]
        if not len(o):
            continue
        inp = (lb.pressure > plo * 100) & (lb.pressure <= phi * 100)
        lm = lb[inp & lb.regime.isin(classes)]
        la = lb[inp]
        print(f"\n######## {site}: {desc}; {len(o)} hours; library {len(lm)} matching states "
              f"({', '.join(classes)}; {plo}-{phi} hPa), {len(la)} at that pressure ########")
        print("== quantiles p5 p25 p50 p75 p95 (number cm-3 at STP; mass ug m-3)")
        for c in cols:
            if c not in o:
                continue
            for lab, sub in (("ARM", o), ("lib match", lm), ("lib all p", la)):
                x = sub[c].values.astype(float)
                q = _wq(x, sub.w.values)
                print(f"  {c:12s} {lab:10s} n={np.isfinite(x).sum():6d} "
                      + " ".join(f"{v:9.3g}" for v in q))
        # tails
        for lab, fn, c in (("dip < 0.7", lambda d: d.dip < 0.7, "dip"),
                           ("bc_frac_pm1 < 0.01", lambda d: d.bc_frac_pm1 < 0.01, "bc_frac_pm1"),
                           ("org_frac_nr > 0.7", lambda d: d.org_frac_nr > 0.7, "org_frac_nr"),
                           ("N_ait > N_acc500", lambda d: d.N_ait > d.N_acc500, "N_ait")):
            v = []
            for sub in (o, lm, la):
                ok = np.isfinite(sub[c].values.astype(float))
                if c == "N_ait":
                    ok &= np.isfinite(sub.N_acc500.values.astype(float))
                v.append((sub.w[ok] * fn(sub[ok])).sum() / sub.w[ok].sum() if ok.any() else np.nan)
            print(f"  share {lab:20s} ARM {v[0]:.3f}  lib match {v[1]:.3f}  lib all p {v[2]:.3f}")
        # joint coverage on the descriptors this site has
        ks = [k for k in tol if k in o and o[k].notna().mean() > 0.2]
        A = np.column_stack([_tx(k, o[k].values.astype(float)) / tol[k] for k in ks])
        A = A[np.isfinite(A).all(1)]
        for lab, ll in (("matching classes", lm), ("all classes at that pressure", la)):
            B = np.column_stack([_tx(k, ll[k].values.astype(float)) / tol[k] for k in ks])
            B = B[np.isfinite(B).all(1)]
            if not len(A) or not len(B):
                continue
            tr = cKDTree(B)
            dist, nn = tr.query(A, p=np.inf)
            over = (np.abs(A - B[nn]) > 1).mean(0)
            print(f"== joint coverage ({', '.join(ks)}) by {lab}: hours with a library state within "
                  f"1x {np.mean(dist <= 1):.3f}, 2x {np.mean(dist <= 2):.3f} (of {len(A)}); "
                  "outside 1x at the nearest: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(ks, over)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("arm")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s = sp.add_parser("compare")
    s.add_argument("arm")
    s.add_argument("lib")
    a = p.parse_args(argv)
    dict(arm=arm, compare=compare)[a.cmd](a)


if __name__ == "__main__":
    main()
