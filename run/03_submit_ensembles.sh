#!/bin/bash
# Submit ensembles, each with its second job (siblings, diagnostics, packing).
#   bash run/03_submit_ensembles.sh 301 302 303
#   AFTER="j1 j2 j3" bash run/03_submit_ensembles.sh 304 305 306
# The run ensembles of the library are 301 to 316; the number sets the random seeds. The release numbers them
# 1 to 16. AFTER: the n-th ensemble starts only after job jn has ended (the second job of an earlier ensemble).
# At most three at a time: before packing, an ensemble and its siblings hold about 230,000 files.
set -euo pipefail
. run/env.sh
S="sbatch --parsable -C cpu -q regular -N 1 --kill-on-invalid-dep=yes --export=ALL"
[ $# -ge 1 ] && [ $# -le 3 ] || { echo "give 1 to 3 ensemble numbers"; exit 1; }
for e in "$@"; do [ ! -e "$RUNS/ens$e" ] || { echo "$RUNS/ens$e exists"; exit 1; }; done
read -r -a after <<< "${AFTER:-}"; i=0
for e in "$@"; do
  export ENS=$e
  d=${after[$i]:+-d afterany:${after[$i]}}; i=$((i+1))
  A=$($S -t 01:45:00 $d run/ensemble.sbatch)
  P=$($S -t 02:30:00 -d afterok:$A run/siblings_and_pack.sbatch)
  echo "ens$e: ensemble $A, siblings and packing $P"
done
