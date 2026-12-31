#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 01:00:00 -J trajectories -o slurm-%x-%j.out
# Air-mass classes, back-trajectories of 2022, the bank of histories and the environment along them.
#   EMIS=DIR sbatch run/02_trajectories.sbatch
# EMIS holds the emission files that define the classes: edgar_m/*_NOx_2022_bkl_*_flx.nc and
# edgar/v8.1_FT2022_AP_NOx_2022_TNR_Ship_flx.nc (EDGAR v8.1), qfed/qfed2.emis_bc.061.2022MMDD.nc4 (QFED v2.6).
#   100,000 trajectories with mixing in the boundary layer;
#   30,000 without it, for the sensitivity;
#   400,000 candidates of a supplement, of which only those that arrive in rare classes are kept.
set -euo pipefail
. run/env.sh
T=$TRAJLIB_WORK/traj
export NUMBA_NUM_THREADS=${SLURM_CPUS_ON_NODE:-128}
[ -s "$T/maps_0p25.npz" ] || python -m scenlib.traj_classes maps "$T/era5" "$EMIS" "$T/maps_0p25.npz"
python -m scenlib.traj_run "$T/era5" "$T/maps_0p25.npz" "$T/traj_run_2022.npz" --n 100000 --seed 1
python -m scenlib.traj_run "$T/era5" "$T/maps_0p25.npz" "$T/traj_run_2022_kin.npz" --n 30000 --seed 2 --no-mix
python -m scenlib.traj_run "$T/era5" "$T/maps_0p25.npz" "$T/traj_run_2022_supp.npz" --n 400000 --seed 3 \
    --keep urban,polluted_continental,biomass_burning,dust,polar
python -m scenlib.traj_stats "$T/traj_run_2022.npz" "$T/traj_bank_2022.npz" "$T/traj_summary_2022.txt" \
    --compare "$T/traj_run_2022_kin.npz" --supplement "$T/traj_run_2022_supp.npz"
python -m scenlib.traj_bank "$T/traj_bank_2022.npz"
python -m scenlib.traj_env "$T"
