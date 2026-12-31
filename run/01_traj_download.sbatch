#!/bin/bash
#SBATCH -C cpu -q shared -c 8 --mem=16G -t 01:00:00 -J traj_download -o slurm-%x-%j.out
# Download the ERA5 fields of the trajectories from the public WeatherBench 2 copy (about 15 GB).
#   sbatch run/01_traj_download.sbatch        (all jobs: from the top directory of the repository)
set -euo pipefail
. run/env.sh
python -m scenlib.traj_era5 "$TRAJLIB_WORK/traj/era5" --workers 16
