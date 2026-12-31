# PartMC-TrajLib

This repository holds the code, the model sources and the reduced data of the paper

> Matthew West and Nicole Riemer, "PartMC-TrajLib v1.0: a library of particle-resolved aerosol populations for the global lower troposphere".

PartMC-TrajLib is a library of aerosol populations in which every computational particle has its own composition. The
populations are simulated with the box model PartMC-MOSAIC along back-trajectories from the ERA5 reanalysis. The
library itself (48 HDF5 files, 128 GB) is in a separate data archive, which the paper cites. To use it, start with
[release/README.md](release/README.md) and the reader [release/read_trajlib.py](release/read_trajlib.py), which are
also in the archive.

| Directory | Contents |
|---|---|
| `model/` | Sources of PartMC and MOSAIC, and `build.sh` |
| `scenlib/` | Python package that makes the trajectories, draws the scenarios, runs the model, writes the library and compares it with observations |
| `run/` | Job scripts that make the library, in order |
| `experiments/` | Tests of the time step and of the rounding, and replays that find the causes of biases |
| `scripts/` | Scripts that make the reduced data and the figures of the paper |
| `data/` | Reduced data behind every figure and number of the paper |
| `figures/` | Figures of the paper |
| `release/` | Description and reader of the library |
| `tests/` | Unit tests |

## Draw the figures

    pip install -r requirements.txt
    bash make_figures.sh

This needs only the files in `data/`. It also writes the numbers that the text quotes to `data/numbers.txt`.

## Make the library

The job scripts are written for Slurm and for the CPU nodes of Perlmutter at NERSC, and need changes on other systems.
Submit them from the top directory of the repository. Set `SBATCH_ACCOUNT` to your account, and `TRAJLIB_WORK` to a
work directory ([scenlib/paths.py](scenlib/paths.py) lists its parts, [run/env.sh](run/env.sh) the other settings).

| Step | Command |
|---|---|
| Build the model | `bash model/build.sh $TRAJLIB_WORK/build` |
| Download the ERA5 fields | `sbatch run/01_traj_download.sbatch` |
| Trajectories and air-mass classes (needs EDGAR and QFED emissions) | `EMIS=DIR sbatch run/02_trajectories.sbatch` |
| Ensembles, siblings, diagnostics | `bash run/03_submit_ensembles.sh 301 302 303`, and so on to 316 |
| Index and public files | `sbatch run/04_release.sbatch` |
| Repeated parcels (Monte Carlo noise) | `sbatch experiments/replay_ensemble4.sbatch seed1 --seed-offset 1` |
| Observations and the other libraries | `sbatch run/05_comparisons.sbatch` |
| The files in `data/` | `sbatch run/06_paper_data.sbatch` |

The head of each script gives its inputs. The run ensembles have the numbers 301 to 316, because the number sets the
random seeds. The library calls them ensembles 1 to 16. The settings of the scenarios are `LIBRARY` in
[scenlib/recipe.py](scenlib/recipe.py).

An ensemble runs for a fixed time on one node, and its parcels start from the states that other parcels have finished
by then. A new run therefore gives other parcels with the same statistics. A replay of a finished parcel with the
same seed (`scenlib.replay`) gives the same result.

Run the unit tests with `python -m pytest tests`.

## License

BSD 3-Clause for the scripts ([LICENSE](LICENSE)). PartMC and MOSAIC keep their own licenses
([model/README.md](model/README.md)), and the measurements keep the terms of their providers
([data/README.md](data/README.md)). The library is under CC BY 4.0.
