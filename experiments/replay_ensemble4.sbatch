#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 04:00:00 -J replay_ens4 -o slurm-%x-%j.out
# Repeat 5 % of the parcels of ensemble 4 (run ensemble 304) with the same inputs and one setting changed:
#   sbatch experiments/replay_ensemble4.sbatch seed1 --seed-offset 1     another random seed (Monte Carlo noise)
#   sbatch experiments/replay_ensemble4.sbatch dt60 --del-t 60           time step of 60 s
# Then: python experiments/timestep_test.py RUNS/ens304 EXPERIMENTS/ens304_seed1 EXPERIMENTS/ens304_dt60
set -euo pipefail
. run/env.sh
V=${1:?name of the variant}; shift
E=$RUNS/ens304; X=$TRAJLIB_WORK/experiments; W=$X/work_$V
mkdir -p "$X"
PIDS=$(python - "$E" <<'PY'
import random, sys
from scenlib import workcopy
done = workcopy.finished(workcopy.records(sys.argv[1]))
print(",".join(map(str, sorted(random.Random(1000003 * 7 + 304).sample(done, round(0.05 * len(done)))))))
PY
)
python -m scenlib.workcopy "$E" "$W" --pids "$PIDS"
python -m scenlib.replay --ens-dir "$W/src" --out "$X/ens304_$V" --variant "$V" --exe "$EXE" --pids "$PIDS" "$@" --jobs 128
python - "$E" "$X/ens304_$V" <<'PY'
import sys
from scenlib import export
base = {k: r for k, r in export._base_recs(sys.argv[1]).items() if r["depth"] >= 2}
print(len(export._variant_diag(sys.argv[2], base, 128)), "states at depth 2 or more")
PY
rm -rf "$W"
