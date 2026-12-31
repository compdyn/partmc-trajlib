"""Directories of the runs and of the data that are too large for the repository.

TRAJLIB_WORK is the work directory (default: ./work), with
  build/          PartMC and MOSAIC (model/build.sh)
  traj/           ERA5 fields and trajectories
  runs/           the ensembles ens301 ... ens316, their siblings, and index.parquet
  obs/            observations and library states reduced for the comparison
  global_model/   populations of the global model
  experiments/    replays with changed settings
TRAJLIB_RELEASE is the directory of the public files of PartMC-TrajLib (default:
TRAJLIB_WORK/partmc_trajlib_v1.0). run/env.sh sets both for the job scripts.
"""
import os

WORK = os.path.abspath(os.environ.get("TRAJLIB_WORK", "work"))
RELEASE = os.path.abspath(os.environ.get("TRAJLIB_RELEASE", os.path.join(WORK, "partmc_trajlib_v1.0")))
TRAJ = os.path.join(WORK, "traj")
RUNS = os.path.join(WORK, "runs")
OBS = os.path.join(WORK, "obs")
MODEL = os.path.join(WORK, "global_model")
EXPERIMENTS = os.path.join(WORK, "experiments")
