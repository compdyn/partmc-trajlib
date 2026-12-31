#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 03:00:00 -J forest_aitken -o slurm-%x-%j.out
# Causes of the low Aitken-mode number of the forest class: 64 parcels of run ensemble 305 with legs of that
# class, replayed with other settings of the dry deposition or of the nucleation (modify.py). The results are
# data/experiments/forest_aitken/deposition.csv (depoff, eps03) and nucleation.csv (nucoff, nucx30, nucall).
#   sbatch experiments/forest_aitken/run.sbatch deposition depoff eps03
#   sbatch experiments/forest_aitken/run.sbatch nucleation nucoff nucx30 nucall
set -euo pipefail
. run/env.sh
NAME=$1; shift
H=experiments/forest_aitken; E=$RUNS/ens305; W=$TRAJLIB_WORK/experiments/forest_$NAME
mkdir -p "$W"
PIDS=$(python - "$RUNS" <<'PY'
import random, sys
import pandas as pd
from scenlib import workcopy
x = pd.read_parquet(sys.argv[1] + "/index.parquet", columns=["ens", "variant", "pid", "regime", "pressure"])
x = x[(x.ens == 305) & (x.variant == "base") & (x.regime == "forest") & (x.pressure > 900e2)]
done = sorted(set(x.pid) & set(workcopy.finished(workcopy.records(sys.argv[1] + "/ens305"))))
print(",".join(map(str, sorted(random.Random(305).sample(done, 64)))))
PY
)
python -m scenlib.workcopy "$E" "$W/work" --pids "$PIDS"
for V in "$@"; do
  cp -r "$W/work/src" "$W/src_$V"
  python $H/modify.py "$W/src_$V" "$V"
  python -m scenlib.replay --ens-dir "$W/src_$V" --out "$W/out_$V" --variant "$V" --exe "$EXE" --pids "$PIDS" \
      --jobs $((128 / $#)) --seg-timeout 7200 &
done
wait
python $H/diagnose.py "$RUNS" "$W" "$NAME.csv" "$@"
