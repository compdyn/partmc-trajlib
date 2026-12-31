#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 04:00:00 -J comparisons -o slurm-%x-%j.out
# Reduce the observations and the other libraries for the comparisons, into $TRAJLIB_WORK/obs and global_model.
#   ATOM  directory with ATom_Aerosol_Properties_V2/ATom_60s_aerosol_data.nc (doi:10.3334/ORNLDAAC/2111) and
#         ATom_merge_V2/MER10_DC8_ATom-?_V2.nc (doi:10.3334/ORNLDAAC/1925)
#   ARM   the directory data/ of the harmonized ARM data (doi:10.6084/m9.figshare.27913806)
#   URBAN the output files of the urban-plume library, unpacked (doi:10.13012/B2IDB-2774261_V1)
#   MPAS  the segments of the global MPAS-PartMC simulation: four snapshots, from MPAS/y2_06, y2_09, y2_12 and y2_15
set -euo pipefail
. run/env.sh
O=$TRAJLIB_WORK/obs; G=$TRAJLIB_WORK/global_model
mkdir -p "$O" "$G"
python -m scenlib.obs_atom atom "$ATOM" --out "$O/atom.npz"
python -m scenlib.obs_arm arm "$ARM" --out "$O/arm.npz"
# a sample of the states of the library, with the same quantities
python -m scenlib.obs_atom lib "$RUNS" --atom "$O/atom.npz" --enses 301-316 --per-class 4000 --jobs 128 --out "$O/lib_atom.npz"
# 500 states of every tenth scenario of the urban-plume library, at hours 1, 7, 13, 19 and 25
for i in $(seq 0 10 1000); do for h in 1 7 13 19 25; do
  f=$URBAN/scenario_$i/scenario_${i}_0001_$(printf %08d $h).nc; [ ! -f "$f" ] || echo "$f"
done; done | sort > "$O/urban_plume_files.txt"
python -m scenlib.obs_atom lib - --atom "$O/atom.npz" --files "$O/urban_plume_files.txt" --per-class 500 --jobs 128 \
    --out "$O/urban_plume.npz"
# the global model below 3 km, pooled to 1,000 or more particles, with the kappa of organic carbon of the library
python -m scenlib.mpas_ref "$G/pooled.csv" "$MPAS"/y2_06 "$MPAS"/y2_09 "$MPAS"/y2_12 "$MPAS"/y2_15 --zmax 3000 --jobs 128 \
    --oc-kappa 0.001 --alt-out "$G/pooled_ockappa0.001.csv"
