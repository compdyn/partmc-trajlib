#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 01:00:00 -J free_trop -o slurm-%x-%j.out
# Causes of the aerosol excess in the lower free troposphere: 31 parcels of run ensemble 302 with states at
# pressures below 900 hPa, replayed with one setting changed at a time (modify.py). The results are in
# data/experiments/lower_free_troposphere.
#   sbatch experiments/lower_free_troposphere/run.sbatch
set -euo pipefail
. run/env.sh
H=experiments/lower_free_troposphere; R=data/experiments/lower_free_troposphere
E=$RUNS/ens302; W=$TRAJLIB_WORK/experiments/lower_free_troposphere
PIDS=$(cat $R/pids.txt)
mkdir -p "$W"
python -m scenlib.workcopy "$E" "$W/work" --pids "$PIDS" --last-seg $R/lastseg.json
python $H/analyze.py "$W/work/src" orig "$W/res_orig.csv"
run() {
  cp -r "$W/work/src" "$W/src_$1"
  python $H/modify.py "$W/src_$1" "$1"
  python -m scenlib.replay --ens-dir "$W/src_$1" --out "$W/out_$1" --variant "$1" --exe "$EXE" --pids "$PIDS" --jobs 32
  python $H/analyze.py "$W/out_$1" "$1" "$W/res_$1.csv"
  rm -rf "$W/src_$1" "$W/out_$1"
}
for X in base noaq noevents noso2; do run $X & done; wait
for X in accsmall accnarrow aitnarrow backhalf; do run $X & done; wait
rm -rf "$W/work"
python $H/compare.py "$W"
