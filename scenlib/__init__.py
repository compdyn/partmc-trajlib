"""Generation of a library of particle-resolved aerosol scenarios with PartMC-MOSAIC.

Trajectories: traj_era5 (download of the ERA5 fields), traj_classes (air-mass classes), traj_run
(back-trajectories), traj_stats and traj_bank (the bank of histories), traj_env (temperature,
humidity, pressure and mixing height along them).

Scenarios and runs: sources (primary aerosol source classes), regimes (the classes, the ranges of
their parameters and the sampling), recipe (the settings of the library), history (legs, rain and
cloud events), partmc_io (PartMC inputs and outputs), ensemble (the pool of parcels run on one
node), replay (parcels run again with changed options: siblings and tests), workcopy (parcels
unpacked for a test), status, quota.

Library: diagnostics (descriptors of size, composition and mixing state of each state), archive
(one tar file per parcel), export (the index), library (reading states), release (the public
files).

Comparisons: obs_atom (ATom), obs_arm (ARM sites), obs_lit (published values), mpas_ref (the
global model).

paths holds the directories.
"""
