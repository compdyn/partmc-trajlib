# Model sources

These are the exact versions that made PartMC-TrajLib v1.0.

| Directory | Contents | Version | License |
|---|---|---|---|
| `PartMC` | Particle-resolved aerosol model | <https://github.com/compdyn/partmc>, branch `scenario-library`, commit `8725549b` | GPL 2, see `PartMC/COPYING` |
| `MOSAIC` | Gas and aerosol chemistry; the library uses `MOSAIC_v2` | <https://github.com/open-atmos/MOSAIC>, commit `aabcc23` with the five branches below merged | BSD, see the PDF files in `MOSAIC` |

An executable that links the two falls under the GPL, because PartMC does.

The branches of MOSAIC are corrections that were not yet part of its main branch when the library was made. They were
merged in this order:

| Branch | Commit |
|---|---|
| `xt-roundoff-tolerance` | `36758c2d` |
| `crustal-threshold-particle-resolved` | `660bd75c` |
| `phase-state-excess-sulfate` | `502c45e0` |
| `soa-substep-driving-force` | `0c968726` |
| `no-negative-salts` | `bd00573d` |

`bash model/build.sh WORK_DIR` builds the model. It needs a Fortran and a C compiler, CMake, and netCDF with its
Fortran interface.
