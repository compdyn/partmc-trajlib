#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 04:00:00 -J paper_data -o slurm-%x-%j.out
# The files of data/, from the release, the library, the comparisons and the repeated parcels of ensemble 4
# (experiments/replay_ensemble4.sbatch). The new files go to $TRAJLIB_WORK/data.
set -euo pipefail
. run/env.sh
D=$TRAJLIB_WORK/data
mkdir -p "$D"
python scripts/prep_release_obs.py "$TRAJLIB_WORK/obs/release_obs.npz" --jobs 120
python scripts/prep_library.py "$D"
python scripts/prep_saturation.py "$D"
python scripts/prep_depth.py "$D/depth_drift.csv"
python scripts/prep_redundancy.py "$D"
python scripts/prep_obs.py "$D"
python scripts/prep_joint.py "$D"
