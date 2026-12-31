#!/bin/bash
#SBATCH -N 1 -J ensemble -o slurm-%x-%j.out
# One ensemble on one CPU node: 128 lanes with one serial PartMC each, for 75 minutes. Submitted by
# run/03_submit_ensembles.sh. Output: $RUNS/ens$ENS.
set -uo pipefail
. run/env.sh
mkdir -p "$RUNS"
python -m scenlib.ensemble --root "$RUNS" --ens "$ENS" --exe "$EXE" --lanes 128 --recipe library \
    --class-weights airmass_sqrt --t-output 10800 --del-t 300 --wall-limit 4500 ${ARGS:-}
