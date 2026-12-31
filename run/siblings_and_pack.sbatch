#!/bin/bash
#SBATCH -N 1 -J siblings -o slurm-%x-%j.out
# After an ensemble: replay a fifth of its parcels with emissions as siblings (internal, diverse), compute the
# diagnostics of all states at depth 2 or more, and pack the three directories (one tar per parcel).
#   sbatch -C cpu -q regular -t 02:30:00 --export=ALL,ENS=301 run/siblings_and_pack.sbatch
set -uo pipefail
. run/env.sh
E=$RUNS/ens$ENS
replay() { python -m scenlib.replay --ens-dir "$E" --out "${E}_$1" --variant "$1" --exe "$EXE" --jobs 128 \
               --frac 0.2 --emitting "${@:2}"; }
replay internal --alpha0 1e4
replay diverse --alpha0-factor 0.2
for v in internal diverse; do
  n=$(wc -l < "${E}_$v/replay.jsonl"); echo "$v: $n segments, $(grep -vc '"rc": 0' "${E}_$v/replay.jsonl") failed"
  [ "$n" -gt 0 ] || exit 1
done
python - "$E" <<'PY' || exit 1
import json, os, sys
from scenlib.archive import list_outputs
E = sys.argv[1]
with open(E + "/files_depth2.txt", "w") as f:       # the states at depth 2 or more, without the t = 0 outputs
    for r in map(json.loads, open(E + "/log.jsonl")):
        if r.get("rc") == 0 and r["depth"] >= 2:
            f.writelines(x + "\n" for x in list_outputs(os.path.dirname(r["final"])) if not x.endswith("_00000001.nc"))
PY
python -m scenlib.diagnostics "$E/diag_depth2.csv" --list "$E/files_depth2.txt" --jobs 128 || exit 1
# --force: pack refuses an ensemble with a recent log, which may still run; here it has ended (afterok)
for d in "$E" "${E}_internal" "${E}_diverse"; do python -m scenlib.archive pack "$d" --jobs 96 --force || exit 1; done
python -m scenlib.archive check "$E"
