#!/bin/bash
# Build MOSAIC and PartMC.
#
#   bash model/build.sh WORK_DIR
#
# Copies the sources to WORK_DIR and leaves the executable in WORK_DIR/partmc-build/partmc. The job scripts expect
# WORK_DIR = $TRAJLIB_WORK/build. The library was built with GNU Fortran on a Cray system, for which the defaults
# are set (first load the modules cray-hdf5-parallel, cray-netcdf-hdf5parallel and cmake). Elsewhere, set:
#   FC, CC             the compilers (default ftn, cc)
#   NETCDF_DIR         the installation of netCDF for C
#   NETCDF_FORTRAN_DIR that of netCDF for Fortran, if it is another one
#   NETCDF_LIB_SUFFIX  so (default), dylib or a
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?give the work directory}
mkdir -p "$work"; work=$(cd "$work" && pwd)
FC=${FC:-ftn}; CC=${CC:-cc}; x=${NETCDF_LIB_SUFFIX:-so}
nf=${NETCDF_FORTRAN_DIR:-$NETCDF_DIR}
mkdir -p "$work/MOSAIC"
[ -d "$work/MOSAIC/MOSAIC_v2" ] || cp -R "$here/MOSAIC/MOSAIC_v2" "$work/MOSAIC/"
[ -d "$work/PartMC" ] || cp -R "$here/PartMC" "$work/"

cd "$work/MOSAIC/MOSAIC_v2"
make -f Makefile.lib FC="$FC" > "$work/build_mosaic.log" 2>&1
export MOSAIC_HOME=$PWD

mkdir -p "$work/partmc-build"; cd "$work/partmc-build"
cmake -S ../PartMC -B . -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_Fortran_COMPILER="$FC" -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_MPI=OFF -DENABLE_MOSAIC=ON \
    -DNETCDF_INCLUDE_DIR="$nf/include" \
    -DNETCDF_C_LIB="$NETCDF_DIR/lib/libnetcdf.$x" \
    -DNETCDF_FORTRAN_LIB="$nf/lib/libnetcdff.$x" > "$work/build_partmc.log" 2>&1
make -j "${JOBS:-8}" partmc >> "$work/build_partmc.log" 2>&1
ls -l "$work/partmc-build/partmc"
