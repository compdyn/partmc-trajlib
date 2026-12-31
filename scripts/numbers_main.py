"""Print every number that the text of the paper quotes, from the files in ../data."""
import json
import os

import numpy as np
import pandas as pd

from common import DATA, load, summary

S = summary()
pd.set_option("display.width", 250)
print("== release")
print("states", S["n_states"], S["by_variant_split"])
tr = sum(v for k, v in S["by_variant_split"].items() if k.endswith("train"))
print("train", tr, "test", S["n_states"] - tr)
print("parcels", S["n_parcels_base"], "replayed", S["n_parcels_replayed"], S["n_parcels_replayed"] / S["n_parcels_base"],
      "with sibling states in the release", S["n_parcels_siblings"])
print("particles", S["n_particles_total"], "mean", S["n_particles_mean"], "p1 p5 p25 p50 p75 p95 p99", S["n_particles_q"])
print("base states by class", S["by_class_base"])
print("all states by class", S["by_class_all"])
print("depth q", S["depth_q"], "max", S["depth_max"])
print("parcel lifetime h", S["parcel_life_h_q"], "legs", S["parcel_legs_q"], "multi-class share", S["parcel_share_multi_class"])
print("parcels by class of last leg", S["parcels_by_arrival_class"])
print("air-mass weight share by class", {k: round(v, 4) for k, v in S["w_airmass_share_by_class"].items()})
print("pressure hPa", [round(v / 100) for v in S["pressure_q"]], "T", S["temperature_q"], "RH", [round(v, 2) for v in S["rh_q"]])
print("states in segments with an event", S["states_with_event"])
A = json.load(open(os.path.join(DATA, "airmass_share.json")))
print("air-mass share at arrival", dict(zip(A["classes"], np.round(A["arrival_share"], 4))), A["n_trajectories"], A["n_supplement"])
bl = np.array(A["arrival_share"][:-1])
print("  of the boundary layer", dict(zip(A["classes"][:-1], np.round(bl / bl.sum(), 3))))
print("trajectories: share one class", S["traj"]["share_one_class"], ">=3 classes", S["traj"]["share_ge3_classes"])
r = pd.read_csv(os.path.join(DATA, "library_ranges.csv"))
print(r[r["class"] == "all_airmass"][["quantity", "p1", "p5", "p50", "p95", "p99"]].to_string())
print(r[r.quantity.isin(["N_gt10", "PM1", "kappa_mean_gt50", "chi_species", "frac_N_bc_gt100"])].pivot(
    index="class", columns="quantity", values="p50").round(3).to_string())

print("\n== siblings")
D = load("siblings.npz")
print("sibling states", S["n_siblings"], "of the free troposphere class", S["n_siblings_free_troposphere"])
for q in ("PM1", "N_gt10", "CCN_0.3", "M_BC", "kappa_mean_gt50", "frac_N_bc_gt100", "chi_species", "chi_hyg",
          "kappa_std_gt50"):
    t = np.abs(D["twin_" + q]); t = t[np.isfinite(t)]
    a = np.abs(D["internal_" + q]); b = np.abs(D["diverse_" + q])
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    print(f"  {q:18s} twin med {np.median(t):.4f} p90 {np.percentile(t, 90):.4f} | internal med {np.median(a):.4f} "
          f"p90 {np.percentile(a, 90):.4f} | diverse med {np.median(b):.4f} p90 {np.percentile(b, 90):.4f} | "
          f"p90 ratio int {np.percentile(a, 90) / np.percentile(t, 90):.1f} div {np.percentile(b, 90) / np.percentile(t, 90):.1f}")
print("twin pairs (end-of-segment, from the first segment with emissions)", S["n_twin_pairs"], "of",
      S["n_twin_pairs_all"], "; twin parcels with emissions", S["n_twin_parcels_emitting"], "of", S["n_twin_parcels"])
for q in ("PM1", "N_gt10", "CCN_0.3", "M_BC", "chi_species", "chi_hyg", "kappa_std_gt50", "frac_N_bc_gt100"):
    t = np.abs(D["twinall_" + q]); t = t[np.isfinite(t)]
    print(f"  all twin pairs {q:18s} med {np.median(t):.4f} p90 {np.percentile(t, 90):.4f}")
print("bulk-matched siblings (PM1, N_gt10, M_BC within the twin p90", {k: round(v, 4) for k, v in S["bulk_match_p90"].items()}, ")")
for v in ("internal", "diverse"):
    r = S["sibling_bulk_matched"][v]
    print(f"  {v}: share {r['share']:.3f} ({r['n']} states); p90 ratio to twin: " + ", ".join(
        f"{q} {r[q]['p90_ratio_to_twin']:.1f}" for q in ("chi_species", "chi_hyg", "kappa_std_gt50", "frac_N_bc_gt100",
                                                         "kappa_mean_gt50", "CCN_0.3")))
E = {m["key"]: m for m in json.loads(str(load("example_states.npz")["meta"]))}
print("sibling example", S["sibling_example"], {k: E[k] for k in ("sib_base", "sib_internal", "sib_diverse")})

print("\n== coverage of observations")
c = pd.read_csv(os.path.join(DATA, "coverage_obs.csv"))
print(" references for ATom: atomfar = another ATom sample more than 1000 km away, relsame = as many base states as samples (rem: of the remote classes)")
print(c.loc[c.kind == "ATom", ["set", "n_obs", "rel1", "rel2", "atomfar1", "atomfar2", "n_atomfar", "relsame1", "relsame2",
                              "relsamerem1", "relsamerem2"]].to_string())
print(c[["set", "n_obs", "n_rel", "rel1", "rel2", "relmatch1", "relmatch2", "reltrain1", "reltrain2", "new1", "new2",
         "end1", "half1", "old1", "old2", "rel500_1", "rel500_2", "rel500_2_min", "rel500_2_max"]].round(3).to_string())
for _, x in c.iterrows():
    print(" ", x["set"], "| descriptors:", x["descriptors"], "| out at nearest:", x["out_at_nearest"])
p = pd.read_csv(os.path.join(DATA, "published_values.csv"))
print("published values", len(p), p.verdict.value_counts().to_dict(), "sources", p.source.nunique())
print(pd.crosstab(p.quantity, p.verdict).to_string())
print(p[p.verdict == "outside"][["quantity", "environment", "statistic", "value", "p1", "p50", "p99"]].to_string())

print("\n== global model")
print(S["model"])
s = pd.read_csv(os.path.join(DATA, "saturation.csv"))
print(s.groupby("n_ens").mean(numeric_only=True).round(4).T.to_string())
G = load("global_model.npz")
w = G["air_mass"].astype(float)
unc = G["dist_release"] > 2
hi = G["inorg_frac"] > 0.97


def wmed(v, m):
    o = np.argsort(v[m]); cc = np.cumsum(w[m][o])
    return float(v[m][o][np.searchsorted(cc, 0.5 * cc[-1])])


print("uncovered (release, 2x) air", w[unc].sum() / w.sum(), "; inorganic > 0.97:", w[unc & hi].sum() / w[unc].sum(),
      "=", w[unc & hi].sum() / w.sum(), "of all air; other:", w[unc & ~hi].sum() / w.sum())
print("  inorganic part south of 40S", w[unc & hi & (G["lat"] < -40)].sum() / w[unc & hi].sum(),
      "; other part within 25 deg of equator", w[unc & ~hi & (np.abs(G["lat"]) < 25)].sum() / w[unc & ~hi].sum())
for k in ("N_100_1000", "PM1", "kappa_mean_gt50", "frac_N_rbc_gt100", "inorg_frac", "bc_frac"):
    f = (lambda x: 10 ** x) if k in ("N_100_1000", "PM1") else (lambda x: x)
    print(f"  {k:18s} uncovered inorganic {f(wmed(G[k], unc & hi)):.3g} | uncovered other {f(wmed(G[k], unc & ~hi)):.3g} "
          f"| covered {f(wmed(G[k], ~unc)):.3g}")

print("\n== biases (medians; ATom vs library, bands 0: >900, 1: 750-900, 2: 650-750 hPa)")
B = load("biases.npz")
q = B["qgrid"]
at = lambda k, x: float(np.interp(x, q, B[k]))
share_below = lambda k, x: float(np.interp(x, B[k], q))
for i in range(3):
    print(f" band {i}")
    for k in ("dip", "f_rbc", "bc_sp2", "kappa_nr_ams", "f_salt", "f_dust", "N_ait", "N_acc", "ccn01_acc", "org_frac_nr"):
        print(f"   {k:14s} ATom p50 {at(f'q_{k}_atom_{i}', .5):.4g} p5 {at(f'q_{k}_atom_{i}', .05):.3g} p95 {at(f'q_{k}_atom_{i}', .95):.3g}"
              f" | release p50 {at(f'q_{k}_rel_{i}', .5):.4g} p5 {at(f'q_{k}_rel_{i}', .05):.3g} p95 {at(f'q_{k}_rel_{i}', .95):.3g}"
              f" | release remote p50 {at(f'q_{k}_relrem_{i}', .5):.4g}")
    print(f"   share dip < 0.7: ATom {share_below(f'q_dip_atom_{i}', .7):.2f} release {share_below(f'q_dip_rel_{i}', .7):.2f}")
    print(f"   share with a minimum between two modes deeper than 0.7 (dip2): ATom {share_below(f'q_dip2_atom_{i}', .7):.2f}"
          f" release {share_below(f'q_dip2_rel_{i}', .7):.2f} release remote {share_below(f'q_dip2_relrem_{i}', .7):.2f}")
    print("   same share if every minimum between two maxima counts: ATom %.2f library sample %.2f" % tuple(B[f"share_anymin_{i}"]))
    print(f"   nr_mass (ug m-3, STP) p50: ATom {at(f'q_nr_mass_atom_{i}', .5):.3g} release {at(f'q_nr_mass_rel_{i}', .5):.3g}"
          f" release remote {at(f'q_nr_mass_relrem_{i}', .5):.3g}")
    print(f"   CO (ppb) ATom p5 {at(f'q_co_atom_{i}', .05):.3g} p50 {at(f'q_co_atom_{i}', .5):.3g} p95 {at(f'q_co_atom_{i}', .95):.3g}")
    print(f"   share f_salt > 0.1: ATom {1 - share_below(f'q_f_salt_atom_{i}', .1):.2f} release remote {1 - share_below(f'q_f_salt_relrem_{i}', .1):.2f}")
    print(f"   f_rbc_true release p50 {at(f'q_f_rbc_true_rel_{i}', .5):.4g}")
    dm = B["dmid"] * 1e9
    j = int(np.argmin(np.abs(dm - 300)))
    print(f"   dN/dlogD at 300 nm: ATom {B[f'spec_atom_{i}'][1][j]:.1f} library sample {B[f'spec_lib_{i}'][1][j]:.1f}")
print(" non-refractory kappa: release max %.4f | ATom share above 0.65 %.3f, their median sulfate fraction %.3f "
      "and organic fraction %.3f, ATom max %.3f" % tuple(B["kappa_nr_hi"]))
print(" samples left out of the kappa statistics because they have the same repeated value", int(B["n_kappa_repeated"]))
print(" continental sites with the classes in the shares of the area around the site (AREA in prep_obs.py): medians")
for site in ("SGP", "COR", "MAO"):
    print("  %s" % site, " | ".join("%s ARM %.3g lib %.3g" % (k, at(f"q_{k}_arm_{site}", .5), at(f"q_{k}_area_{site}", .5))
                                    for k in ("N_ait", "N_acc500", "bc_frac_pm1", "nr_mass")),
          "| share ait>acc ARM %.2f lib %.2f" % tuple(B[f"share_ait_gt_acc_{site}"]),
          "| share dip2<0.7 ARM %.2f lib %.2f" % (share_below(f"q_dip2_arm_{site}", .7), share_below(f"q_dip2_area_{site}", .7)))
print(" replays with the surface term of the particle deposition reduced tenfold, medians: N_ait %.0f -> %.0f, N_acc %.0f -> %.0f"
      % tuple(at(f"q_{k}_dep_{s}", .5) for k in ("N_ait", "N_acc") for s in ("orig", "low")))
dm = B["dmid"] * 1e9
for i in range(3):
    print(f" median size distribution, remote classes / ATom, band {i}:", ", ".join(
        "%d-%d nm %.2f" % (lo, hi, B[f"spec_librem_{i}"][1][(dm >= lo) & (dm < hi)].sum()
                           / B[f"spec_atom_{i}"][1][(dm >= lo) & (dm < hi)].sum())
        for lo, hi in ((12, 30), (150, 250), (250, 400), (400, 700))))
PIL = os.path.join(DATA, "experiments", "lower_free_troposphere")
pids = [int(x) for x in open(os.path.join(PIL, "pids.txt")).read().split(",")]
rep = {e: pd.read_csv(os.path.join(PIL, f"res_{e}.csv")).query("pid in @pids").set_index(["pid", "seg", "k"])
       for e in ("base", "aitnarrow", "accsmall", "noaq")}
ix = rep["base"].dropna(subset=["N_acc"]).index
for e in rep:
    ix = ix.intersection(rep[e].dropna(subset=["N_acc"]).index)


def wmedian(v, wt):
    k = np.isfinite(v) & (wt > 0)
    o = np.argsort(v[k]); cc = np.cumsum(wt[k][o])
    return float(v[k][o][np.searchsorted(cc, 0.5 * cc[-1])])


b0 = rep["base"].loc[ix]
print(f" replays of the free troposphere parcels, {len(ix)} states: change with the narrower Aitken mode of the air from aloft")
for k in ("N_ait", "N_acc", "nr_mass", "N_gt250"):
    m0, m1 = (wmedian(rep[e].loc[ix][k].values, b0.w_airmass.values) for e in ("base", "aitnarrow"))
    r = wmedian((rep["aitnarrow"].loc[ix][k] / b0[k]).values, b0.w_airmass.values)
    print(f"   {k:8s} median {m0:.3g} -> {m1:.3g}; median ratio per state {r:.3f}")
    if k in ("N_acc", "nr_mass"):
        lib2, atom2 = at(f"q_{k}_relrem_2", .5), at(f"q_{k}_atom_2", .5)
        print(f"            share of the excess at 650-750 hPa that this ratio removes {lib2 * (1 - r) / (lib2 - atom2):.2f}")
for k in ("nr_mass", "N_gt250"):
    m0, m1 = (wmedian(rep[e].loc[ix][k].values, b0.w_airmass.values) for e in ("base", "accsmall"))
    print(f"   {k:8s} with 0.7 times the diameter of the prescribed accumulation modes: median {m0:.3g} -> {m1:.3g}; "
          f"median ratio per state {wmedian((rep['accsmall'].loc[ix][k] / b0[k]).values, b0.w_airmass.values):.3f}")
GL = np.load(os.path.join(DATA, "global_model_lib.npz"))
_m = GL["frac_N_rbc_gt100"] > 0.25
print(f" library states with a BC core in more than 0.25 of the particles > 100 nm: median kappa {np.median(GL['kappa_mean_gt50'][_m]):.3f} ({_m.sum()} states of the sample)")
for site in [str(x) for x in B["sites"]]:
    line = f" {site:8s}"
    for k in ("dip", "ait_acc", "bc_frac_pm1", "org_frac_nr", "N_ait", "N_acc500", "kappa_ccn02"):
        line += f" | {k} ARM {at(f'q_{k}_arm_{site}', .5):.3g} lib {at(f'q_{k}_rel_{site}', .5):.3g}"
    line += f" | share ait>acc ARM {1 - share_below(f'q_ait_acc_arm_{site}', 1):.2f} lib {1 - share_below(f'q_ait_acc_rel_{site}', 1):.2f}"
    line += f" | share dip<0.7 ARM {share_below(f'q_dip_arm_{site}', .7):.2f} lib {share_below(f'q_dip_rel_{site}', .7):.2f}"
    line += f" | share dip2<0.7 ARM {share_below(f'q_dip2_arm_{site}', .7):.2f} lib {share_below(f'q_dip2_rel_{site}', .7):.2f}"
    line += f" | nr_mass ARM {at(f'q_nr_mass_arm_{site}', .5):.3g} lib {at(f'q_nr_mass_rel_{site}', .5):.3g}"
    print(line)

print("\n== aged biomass-burning particle type (weighted share of samples or states with f_bb > 0.2)")
print(" the library values are from the sample of library states that has the particle sources (lib_atom.npz)")
for band in range(3):
    print(" band %d ATom %.4f | library %.4f | library, remote classes %.4f" % ((band,) + tuple(B[f"share_f_bb_{band}"])))

print("\n== gases and aerosol mass against the generation depth (base states; medians by class and depth)")
dd = pd.read_csv(os.path.join(DATA, "depth_drift.csv"))
x = dd[dd.set == "depth"]
x = x[x.regime.isin(["marine", "free_troposphere", "polar", "polluted_continental", "forest"])]
print(x.drop(columns=["set", "stat"]).to_string(index=False))
print("remote classes by pressure range, air-mass-weighted quantiles")
print(dd[dd.set == "band"].drop(columns=["set", "regime"]).to_string(index=False))

print("\n== joint test against ATom below 3 km (prep_joint.py): share matched / share matched with the organic fraction")
J = json.load(open(os.path.join(DATA, "joint_atom.json")))
print(" samples", J["n_obs"], "| remote-class states", J["n_states_remote"], "base", J["n_states_remote_base"],
      "| lowest pressure of the samples (hPa) %.0f" % J["obs_pressure_min_hPa"])
for k in ("all_states", "base_states", "train_states"):
    print(" %-13s" % k, {g: "%.3f / %.3f" % tuple(v) for g, v in J[k].items()})
print(" quantity beyond its limit at the nearest state, share of the unmatched samples",
      {k: round(v, 2) for k, v in J["unmatched_exceeds"].items()})
print(" base states, one per parcel: 500 states mean %.3f (%.3f-%.3f); 4000 states mean %.3f (%.3f-%.3f)"
      % (tuple(J["subset_500"]) + tuple(J["subset_4000"])))
print(" CO (ppb) p5 p50 p95 by latitude, ATom below 3 km | base states of the remote classes above 700 hPa")
for b in J["co_by_latitude"]:
    print("  %4d to %3d: ATom %s (n=%d) | library %s (n=%d)" % (b["lat"][0], b["lat"][1], np.round(b["obs"], 1), b["n_obs"],
                                                         np.round(b["lib"], 1), b["n_lib"]))
print("  all: ATom", np.round(J["co_remote_q"]["obs"], 1), "library", np.round(J["co_remote_q"]["lib"], 1))
print(" marine base states within 23 deg of the equator: share below 288 K %.3f, T p5 p50 p95 %s"
      % (J["marine_tropics_T_below_288"], np.round(J["marine_tropics_T_q"], 1)))
print(" share at 850-980 hPa", J["remote_share_850_980hPa"], "above 900 hPa", J["remote_share_above_900hPa"])
print(" share polluted (CO >= 120 ppb and N_acc >= 300)", J["polluted_share"])

print("\n== Monte Carlo noise and redundancy (prep_redundancy.py; base states of the full library)")
Rd = json.load(open(os.path.join(DATA, "redundancy.json")))
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in Rd.items() if not isinstance(v, (dict, list))})
print(" share of the variance that is noise", {k: round(v, 4) for k, v in Rd["noise_variance_share"].items()},
      "max %.4f" % max(Rd["noise_variance_share"].values()))
print(" distinct share by class, median noise distance", {k: round(v, 2) for k, v in Rd["distinct_share_by_class_median"].items()})
print(" distinct share by class, p90 noise distance", {k: round(v, 2) for k, v in Rd["distinct_share_by_class_p90"].items()})
