# Reduced data

These files hold the data behind every figure and table of the paper. Each file is written by the script named below.

| File | Written by |
|---|---|
| `library_ranges.csv`, `siblings.npz`, `example_states.npz`, `class_map.npz`, `global_model.npz`, `global_model_lib.npz`, `library_summary.json` | `scripts/prep_library.py` |
| `saturation.csv`, `airmass_share.json` | `scripts/prep_saturation.py` |
| `depth_drift.csv` | `scripts/prep_depth.py` |
| `coverage_obs.csv`, `old_new.npz`, `biases.npz`, `published_values.csv` | `scripts/prep_obs.py` |
| `joint_atom.json` | `scripts/prep_joint.py` |
| `redundancy.json` | `scripts/prep_redundancy.py` |
| `numbers.txt` | `scripts/numbers_main.py` (through `make_figures.sh`) |
| `observed_values.csv` | values that we collected from publications, each with its source |
| `experiments/lower_free_troposphere/` | `experiments/lower_free_troposphere/analyze.py`; `pids.txt` and `lastseg.json` list the parcels and their last segments |
| `experiments/forest_aitken/` | `experiments/forest_aitken/diagnose.py` |
| `experiments/tests/` | `experiments/timestep_test.py` and `experiments/rounding_test.py` |

In the names of files and columns, "old" is the urban-plume library of Gasparik et al. (2020), and "twin" is a parcel
that was repeated with another random seed.

## Measurements and other sources

The measurements belong to their providers. Cite them if you use the values; the paper lists the references. The files
contain statistics, class codes and derived properties of single samples, not the original data.

| Source | Used in | Where |
|---|---|---|
| ATom aerosol properties and merged data (ORNL DAAC) | `coverage_obs.csv`, `old_new.npz`, `biases.npz`, `joint_atom.json` | doi:10.3334/ORNLDAAC/2111, doi:10.3334/ORNLDAAC/1925 |
| Harmonized data of eight ARM sites (Andrews et al., 2025) | `coverage_obs.csv`, `old_new.npz`, `biases.npz` | doi:10.6084/m9.figshare.27913806 (CC0) |
| Urban-plume library (Gasparik et al.) | `coverage_obs.csv`, `old_new.npz` | doi:10.13012/B2IDB-2774261_V1 (CC0) |
| Published values | `observed_values.csv`, `published_values.csv` | DOI of each publication in the file |
| EDGAR v8.1, QFED v2.6 and ERA5 (from WeatherBench 2) | `class_map.npz` | providers in the paper |
| Global simulation with MPAS-PartMC | `global_model.npz`, `global_model_lib.npz` | the paper on that model |

`class_map.npz` contains modified Copernicus Climate Change Service information (2022). Neither the European
Commission nor ECMWF is responsible for any use of it.
