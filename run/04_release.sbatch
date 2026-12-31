#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 08:00:00 -J release -o slurm-%x-%j.out
# The index of the library ($RUNS/index.parquet), then the public files in $TRAJLIB_RELEASE: the last state
# of each segment as HDF5, their index, and a check of 1,000 states against the library.
set -euo pipefail
. run/env.sh
[ -s "$RUNS/index.parquet" ] || python -m scenlib.export index "$RUNS" --runs "$RUNS" --enses 301-316 \
    --test-enses 304 308 312 316
[ ! -e "$TRAJLIB_RELEASE" ] || { echo "$TRAJLIB_RELEASE exists"; exit 1; }
mkdir -p "$TRAJLIB_RELEASE"
python -m scenlib.release build "$RUNS" "$TRAJLIB_RELEASE" --jobs 48
python -m scenlib.release index "$TRAJLIB_RELEASE"
python -m scenlib.release verify "$RUNS" "$TRAJLIB_RELEASE" --n 1000
cp -p release/read_trajlib.py release/README.md "$TRAJLIB_RELEASE/"
