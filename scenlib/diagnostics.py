"""Per-state descriptors of a PartMC particle population.

  python -m scenlib.diagnostics OUT.csv FILE.nc ... [--jobs N]

For each PartMC output file, one row: environment, number and mass concentrations, size
classes, dry hygroscopicity, CCN at three supersaturations, mixing state indices, BC mixing,
particle ages and the number of computational particles. The same code runs on the urban-plume library
(Gasparik et al. 2020) and on the new runs, so the two can be compared.
"""
import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

INORG = ["SO4", "NO3", "Cl", "NH4", "MSA", "CO3", "Na", "Ca"]
ORG = ["ARO1", "ARO2", "ALK1", "OLE1", "API1", "API2", "LIM1", "LIM2", "OC"]
A_KELVIN = 4 * 0.072 * 0.018 / (8.314 * 298.15 * 1000.0)   # m, water at 298 K
SUPERSAT = (0.001, 0.003, 0.01)


def _entropy_rows(f):
    """Shannon entropy of each row of fractions f (rows sum to 1 or 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(f > 0, -f * np.log(f), 0.0)
    return t.sum(axis=1)


def mixing_state_index(mass, n):
    """chi of Riemer and West (2013) for per-particle masses mass (n_part, n_group), weighted by
    the number concentration n of each computational particle."""
    m = mass * n[:, None]
    tot = m.sum()
    if tot <= 0:
        return float("nan")
    m_i = m.sum(axis=1)
    keep = m_i > 0
    p_i = m_i[keep] / tot
    f = m[keep] / m_i[keep, None]
    h_alpha = (p_i * _entropy_rows(f)).sum()
    bulk = m.sum(axis=0) / tot
    h_gamma = _entropy_rows(bulk[None, :])[0]
    d_alpha, d_gamma = math.exp(h_alpha), math.exp(h_gamma)
    if d_gamma - 1 < 1e-12:
        return float("nan")
    return (d_alpha - 1) / (d_gamma - 1)


def describe(path):
    from .archive import open_nc
    with open_nc(path) as d:
        v = d.variables
        names = [s.strip() for s in v["aero_species"].getncattr("names").split(",")]
        row = dict(file=path)
        for k in ("temperature", "relative_humidity", "pressure", "elapsed_time", "height"):
            if k in v:
                row[k] = float(v[k][...])
        if "aero_particle" not in d.dimensions or len(d.dimensions["aero_particle"]) == 0:
            row["n_part"] = 0
            return row
        mass = np.asarray(v["aero_particle_mass"][:], dtype=float)
        if mass.shape[1] != len(names):
            mass = mass.T
        n = np.asarray(v["aero_num_conc"][:], dtype=float)
        rho = np.asarray(v["aero_density"][:], dtype=float)
        kappa = np.asarray(v["aero_kappa"][:], dtype=float)
        comp = None
        if "aero_component_create_time" in v and "aero_component_start_ind" in v:
            comp = (np.asarray(v["aero_component_start_ind"][:]),
                    np.asarray(v["aero_component_len"][:]),
                    np.asarray(v["aero_component_create_time"][:], dtype=float))
    age = length = None
    if comp is not None and "elapsed_time" in row:
        # particle age from the oldest component
        start, length, ctime = comp
        oldest = np.array([ctime[s - 1:s - 1 + l].min() if l > 0 else np.nan
                           for s, l in zip(start, length)])
        age = row["elapsed_time"] - oldest
    return describe_arrays(mass, n, rho, kappa, names, row=row, age=age, n_comp=length)


def describe_arrays(mass, n, rho, kappa, names, row=None, age=None, n_comp=None):
    """Descriptors of one population given as arrays: mass (n_part, n_species) kg per particle,
    n (n_part) number concentration (m-3) each computational particle represents, rho and kappa
    (n_species) species densities (kg m-3) and hygroscopicities, names the species names (as
    PartMC's aero_data; H2O is excluded from all dry quantities). Optional: age (s) and number of
    components n_comp per particle, for age_mean_h and n_comp_mean. row: dict the descriptors are
    added to (keys already in it, e.g. the environment, come first). Returns the row."""
    row = {} if row is None else row
    mass = np.asarray(mass, dtype=float)
    n = np.asarray(n, dtype=float)
    rho = np.asarray(rho, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    if len(n) == 0:
        row["n_part"] = 0
        return row
    idx = {s: i for i, s in enumerate(names)}
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    vol = mass / rho[None, :]
    vdry = vol[:, dry].sum(axis=1)
    ddry = (6 * vdry / math.pi) ** (1 / 3)
    row["n_part"] = len(n)
    row["N_tot"] = n.sum() / 1e6                               # cm-3
    row["N_gt10"] = n[ddry > 1e-8].sum() / 1e6
    row["N_lt100"] = n[ddry < 1e-7].sum() / 1e6
    row["N_100_1000"] = n[(ddry >= 1e-7) & (ddry < 1e-6)].sum() / 1e6
    row["N_gt1000"] = n[ddry >= 1e-6].sum() / 1e6
    mdry = mass[:, dry].sum(axis=1)
    row["M_tot"] = (n * mdry).sum() * 1e9                      # ug m-3
    row["PM1"] = (n * mdry)[ddry < 1e-6].sum() * 1e9
    row["PM2p5"] = (n * mdry)[ddry < 2.5e-6].sum() * 1e9
    for s in names:
        if s != "H2O":
            row["M_" + s] = (n * mass[:, idx[s]]).sum() * 1e9
    # number-weighted mean dry diameter moments
    if n.sum() > 0:
        lnd = np.log(ddry)
        mu = (n * lnd).sum() / n.sum()
        row["Dg_num"] = math.exp(mu)
        row["sigma_g_num"] = math.exp(math.sqrt(max((n * (lnd - mu) ** 2).sum() / n.sum(), 0)))
    # dry hygroscopicity and CCN
    kap = (vol[:, dry] * kappa[None, dry]).sum(axis=1) / np.maximum(vdry, 1e-300)
    big = ddry > 5e-8
    if n[big].sum() > 0:
        row["kappa_mean_gt50"] = (n[big] * kap[big]).sum() / n[big].sum()
        row["kappa_std_gt50"] = math.sqrt(max((n[big] * (kap[big] - row["kappa_mean_gt50"])
                                                ** 2).sum() / n[big].sum(), 0))
    kap_c = np.maximum(kap, 1e-4)
    s_crit = np.sqrt(4 * A_KELVIN ** 3 / (27 * kap_c * ddry ** 3))
    for s in SUPERSAT:
        row[f"CCN_{s * 100:g}"] = n[s_crit <= s].sum() / 1e6
    # mixing state indices
    groups_all = mass[:, dry]
    row["chi_species"] = mixing_state_index(groups_all, n)
    ib = idx.get("BC")
    inorg = [idx[s] for s in INORG if s in idx]
    org = [idx[s] for s in ORG if s in idx]
    oin = [idx[s] for s in ("OIN",) if s in idx]
    if ib is not None:
        bc = mass[:, ib]
        rest = mdry - bc
        row["chi_bc"] = mixing_state_index(np.stack([bc, rest], axis=1), n)
        # BC-containing: BC at least 0.5% of the dry mass (about the SP2 detection limit
        # for a 300 nm particle)
        has_bc = bc >= 0.005 * mdry
        acc = ddry > 1e-7
        row["frac_N_bc_gt100"] = n[acc & has_bc].sum() / max(n[acc].sum(), 1e-300)
        vbc = vol[:, ib]
        if (n * vbc)[has_bc].sum() > 0:
            # BC-mass-weighted mean BC volume fraction of BC-containing particles
            w = (n * mass[:, ib])[has_bc]
            row["bc_volfrac_bcmass_wtd"] = (w * vbc[has_bc] / vdry[has_bc]).sum() / w.sum()
        # SP2-like: a refractory BC core of at least 0.5 fg (about 80 nm mass-equivalent
        # diameter), the usual SP2 detection limit
        row["frac_N_rbc_gt100"] = n[acc & (bc >= 0.5e-18)].sum() / max(n[acc].sum(), 1e-300)
    # single-particle-mass-spectrometer-like classes for particles above 200 nm: dust (OIN, CO3,
    # Ca) at least 5% of the dry mass, or sea salt by its sodium (about 30% of its mass), at
    # least 1.5%. Chloride does not count: it is also in ammonium chloride. As in obs_atom.
    big200 = ddry > 2e-7
    n200 = max(n[big200].sum(), 1e-300)
    dust_m = sum(mass[:, idx[s]] for s in ("OIN", "CO3", "Ca") if s in idx)
    na_m = mass[:, idx["Na"]] if "Na" in idx else np.zeros(len(n))
    row["frac_N_dust_gt200"] = n[big200 & (dust_m >= 0.05 * mdry)].sum() / n200
    row["frac_N_salt_gt200"] = n[big200 & (na_m >= 0.015 * mdry)].sum() / n200
    hyg = np.stack([mass[:, inorg].sum(axis=1), mass[:, org].sum(axis=1),
                    mass[:, oin].sum(axis=1) + (mass[:, ib] if ib is not None else 0)], axis=1)
    row["chi_hyg"] = mixing_state_index(hyg, n)
    # particle ages, number weighted
    if age is not None:
        age = np.asarray(age, dtype=float)
        ok = np.isfinite(age)
        if n[ok].sum() > 0:
            row["age_mean_h"] = (n[ok] * age[ok]).sum() / n[ok].sum() / 3600.0
    if n_comp is not None:
        row["n_comp_mean"] = float((n * n_comp).sum() / n.sum())
    return row


def write_rows(out, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    p.add_argument("files", nargs="*")
    p.add_argument("--list", help="file with one NetCDF path per line")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    files = list(a.files)
    if a.list:
        files += [l.strip() for l in open(a.list) if l.strip()]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(describe, files, chunksize=4))
    write_rows(a.out, rows)
    print(f"{len(rows)} rows -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
