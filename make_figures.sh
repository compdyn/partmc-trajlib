#!/bin/bash
# Draw all figures of the paper from data/ into figures/, and write the numbers that the text quotes to
# data/numbers.txt (less than a minute). PYTHON sets the interpreter.
set -u
cd "$(dirname "$0")/scripts"
export PYTHONDONTWRITEBYTECODE=1
P=${PYTHON:-python3}
pids=(); fail=0
for f in plot_*.py; do "$P" "$f" & pids+=($!); done
"$P" numbers_main.py > ../data/numbers.txt & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit $fail
