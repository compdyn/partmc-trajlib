"""Compare the library with published observational values (data/observed_values.csv).

Each target row (a statistic of a quantity in one kind of environment) is placed within the
air-mass-weighted distribution of the matching library quantity over the library states of the
matching air classes (ENV). The verdict says whether the published value lies inside the
library's 5-95% range ("in range") or only inside its 1-99% range ("tail"); for a published
median, mean or range it also says whether it lies inside the library's 25-75% range.

    python -m scenlib.obs_lit data/observed_values.csv lib_atom.npz      # library from obs_atom lib

Not every published quantity has a library counterpart with the same definition: rows whose
quantity is not in QMAP are listed as skipped. Size cuts differ between instruments; QMAP uses
the closest library definition, and the row's size_range column says what was measured.
"""
import argparse
import io

import numpy as np

from .obs_atom import _wq

CONT = ("polluted_continental", "forest", "dust", "biomass_burning", "urban", "fresh_plume")
# environment: (library classes, pressure window hPa)
ENV = {
    "remote_marine_bl": (("marine",), (900, 1100)),
    "coastal_marine": (("coastal_shipping", "marine"), (900, 1100)),
    "arctic": (("polar",), (650, 1100)),
    "antarctic": (("polar",), (650, 1100)),
    "remote_ft": (("free_troposphere",), (650, 900)),
    "mountain_ft": (("free_troposphere",) + CONT, (650, 800)),
    "continental_rural": (("forest", "polluted_continental", "dust"), (850, 1100)),
    "continental_polluted": (("polluted_continental",), (850, 1100)),
    "urban": (("urban", "fresh_plume"), (850, 1100)),
    "forest": (("forest",), (850, 1100)),
    "biomass_burning": (("biomass_burning",), (650, 1100)),
    "dust_influenced": (("dust",), (650, 1100)),
}
# published quantity: (library column, factor to the published units)
QMAP = {
    "rBC_number_fraction": ("f_rbc_gt100", 1.0),
    "rBC_count_median_diameter": ("rbc_cmd", 1.0),
    "rBC_mass_median_diameter": ("rbc_mmd", 1.0),
    "rBC_mean_mass_diameter": ("rbc_dmm", 1.0),
    "N50": ("N50", 1.0),
    "N100": ("N100", 1.0),
    "total_number": ("N_tot10", 1.0),
    "N100_over_Ntot": ("N100_over_Ntot", 1.0),
    "aitken_mode_number": ("N_ait", 1.0),
    "accumulation_mode_number": ("N_acc", 1.0),
    "aitken_mode_diameter": ("d_ait_peak", 1.0),
    "accumulation_mode_diameter": ("d_acc_peak", 1.0),
    "hoppel_minimum_diameter": ("d_hoppel", 1.0),
    "CCN_0.2pct": ("CCN_0.2", 1.0),
    "sea_salt_mass": ("salt_pm25", 1.0),
    "fine_dust_mass": ("dust_pm25", 1.0),
    "mixing_state_index_chi": ("chi_ams5", 100.0),
    "HTDMA_LH_number_fraction": ("htdma_lh", 1.0),
    "HTDMA_Gf_NH": ("gf_nh", 1.0),
    "HTDMA_Gf_LH": ("gf_lh", 1.0),
    "HTDMA_Gf_MH": ("gf_mh", 1.0),
    "dust_number_fraction": ("f_dust", 1.0),
    "sea_spray_number_fraction": ("f_salt", 1.0),
}
UNIT_FIX = {"percent": 0.01}      # published fractions given in percent, when the column is a fraction


def main(argv=None):
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("targets")
    p.add_argument("lib")
    a = p.parse_args(argv)
    t = pd.read_csv(a.targets)
    lb = pd.read_json(io.StringIO(str(np.load(a.lib)["meta"])))
    lb["N100_over_Ntot"] = lb.N100 / lb.N_tot10
    print(f"published targets: {len(t)} rows; library: {len(lb)} states\n")
    skipped = t[~t.quantity.isin(QMAP)].quantity.value_counts()
    summary = []
    for q, (colname, fac) in QMAP.items():
        rows = t[t.quantity == q]
        if not len(rows):
            continue
        print(f"######## {q} (library: {colname}) ########")
        for _, row in rows.iterrows():
            if "model" in f"{row.site_or_campaign} {row.definition}".lower():
                continue                    # model values, not observations
            env = row.environment
            classes, (plo, phi) = ENV.get(env, (tuple(lb.regime.unique()), (650, 1100)))
            sub = lb[lb.regime.isin(classes) & (lb.pressure > plo * 100) & (lb.pressure <= phi * 100)]
            x = sub[colname].values.astype(float) * fac
            val = float(row.value)
            if str(row.units).strip() == "percent" and fac == 1.0:
                val *= UNIT_FIX["percent"]
            qs = _wq(x, sub.w.values, (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99))
            if not np.isfinite(qs[0]):
                continue
            if qs[1] <= val <= qs[5]:
                verdict = "in range" + (", typical" if qs[2] <= val <= qs[4] else "")
            elif qs[0] <= val <= qs[6]:
                verdict = "tail"
            else:
                verdict = "OUTSIDE " + ("(below)" if val < qs[0] else "(above)")
            summary.append((q, env, row.statistic, verdict.split(",")[0].split(" (")[0]))
            print(f"  {env:20s} {str(row.site_or_campaign)[:38]:38s} {row.statistic:10s} {val:9.3g} "
                  f"| lib p5 {qs[1]:8.3g} p50 {qs[3]:8.3g} p95 {qs[5]:8.3g} | {verdict}"
                  f"  [{row.source}; {str(row.size_range)[:30]}]")
        print()
    s = pd.DataFrame(summary, columns=["quantity", "env", "stat", "verdict"])
    print("== summary: rows by verdict")
    print(pd.crosstab(s.quantity, s.verdict).to_string())
    print("\n== summary by environment")
    print(pd.crosstab(s.env, s.verdict).to_string())
    print("\nskipped (no library counterpart with the same definition): "
          + ", ".join(f"{k} ({v})" for k, v in skipped.items()))


if __name__ == "__main__":
    main()
