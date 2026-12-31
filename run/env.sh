# Settings of the job scripts; each of them reads this file. Set the variables before a job to change them.
# The scripts are written for Slurm and the CPU nodes of Perlmutter at NERSC (128 cores). Set
# SBATCH_ACCOUNT to your account.
export TRAJLIB_WORK=${TRAJLIB_WORK:-$SCRATCH/trajlib}                               # see scenlib/paths.py
export TRAJLIB_RELEASE=${TRAJLIB_RELEASE:-$TRAJLIB_WORK/partmc_trajlib_v1.0}
export RUNS=${RUNS:-$TRAJLIB_WORK/runs}
export EXE=${EXE:-$TRAJLIB_WORK/build/partmc-build/partmc}
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
module load python cray-hdf5-parallel cray-netcdf-hdf5parallel >/dev/null 2>&1 || true
