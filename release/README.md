# PartMC-TrajLib v1.0

A library of particle-resolved aerosol populations for the global lower troposphere, simulated with
PartMC-MOSAIC along ERA5 back-trajectories ("the trajectory library"). Each state is the full list of
computational particles of one air parcel at one time, with the mass of each of 20 species in
each particle and the number concentration it represents, plus the parcel's gases and
environment. For training and testing aerosol representations, and as realistic initial
conditions for particle-resolved and modal models.

## Start here

- `README.md`: this file.
- `index.parquet`: one row per state (columns below). Select states here.
- `trajlib_ensNN_VARIANT.h5`: the states, one file per ensemble (01–16) and variant
  (`base`, `internal`, `diverse`).
- `read_trajlib.py`: a reader (numpy and h5py; pandas and pyarrow for the index).

```python
from read_trajlib import load_index, read_state
idx = load_index(root)
st = read_state(root, idx.iloc[0])
st["mass"].shape                      # (n_particles, 20), kg per particle, species st["names"]
st["num_conc"].sum() / 1e6            # cm^-3, equals idx.iloc[0].N_tot
```

## What is in it

| | |
|---|---|
| States | 366,722: 291,466 base, 37,628 internal-mixture siblings, 37,628 diverse-emission siblings; 3.45 × 10⁹ particles |
| Parcels | 41,684 in 16 independent ensembles; 6,482 of them replayed as siblings |
| Particles per state | about 9,400 computational particles on average |
| Aerosol species | SO4, NO3, Cl, NH4, MSA, ARO1, ARO2, ALK1, OLE1, API1, API2, LIM1, LIM2, CO3, Na, Ca, OIN, OC, BC, H2O |
| Gas species | the 77 PartMC-MOSAIC gases |
| Environment | 550–1030 hPa; generation depth 2–89, median 35 |
| Size | 128 GB in 48 files |

This release holds the **last state of every 6-hour segment** of every parcel. The full
library also has the state 3 hours into each segment (759,856 states in all). The
end-of-segment state is the one each parcel carries into its next segment, so every parcel and
every segment is here. The 6 sibling states that are identical to their base state are left
out (see Siblings below).

Coverage of this release, as the share of observations or of air mass that has a release state
within the matching tolerance and, in brackets, within twice the tolerance:

| Reference | Share covered |
|---|---|
| ATom aircraft samples, pressure above 900 hPa | 0.72 (0.97) |
| ATom, 750–900 hPa | 0.64 (0.92) |
| ATom, 650–750 hPa | 0.54 (0.84) |
| Hours at eight ARM sites, states in the site's pressure range | 0.96–1.00 at seven sites, 0.85 (0.98) at Ascension Island |
| Air mass below 3 km of a global particle-resolved model run | 0.79 (0.97) |
| 212 published values (25 sources) | 168 within the range of the matching states, 29 in its tails, 15 outside |

The full library covers slightly more: 0.82 (0.97) of the air mass of the model run, with its
base states alone.

In these comparisons the non-refractory mass, composition and κ of a state count the particles
below 1 µm vacuum aerodynamic diameter (dry diameter × particle density / 1000 kg m⁻³), as an
aerosol mass spectrometer sees them.

## File layout (HDF5)

| dataset | shape, type | meaning |
|---|---|---|
| `species/name`, `density`, `kappa`, `molec_weight`, `num_ions` | (20,) | aerosol species and their properties (kg m⁻³, 1, kg mol⁻¹) |
| `gas_species/name` | (77,) | gas species |
| `particles/mass` | (n_particles_total, 20) float32 | kg of each species in each computational particle |
| `particles/num_conc` | (n_particles_total,) float32 | number concentration each computational particle represents, m⁻³ |
| `states/<column>` | (n_states,) | the index columns below, one row per state |
| `states/gas_mixing_ratio` | (n_states, 77) float32 | gas mixing ratios, ppb |
| `states/particle_start`, `n_particles` | (n_states,) | the state's particles are rows `particle_start : particle_start + n_particles` |

Compression: gzip level 6 with byte shuffle (readable by any HDF5 library, no plugins).

## Precision

- **Masses** are rounded to 16 significant bits (about 5 decimal digits; relative error at
  most 7.6 × 10⁻⁶ of each value) and stored in single precision. The rounding is relative to
  each value, so the bound holds for every species on every particle, however small the
  amount; no nonzero value becomes zero. Amounts below 1.4 × 10⁻⁴⁵ kg (far below one molecule)
  are outside single precision and are zero. Checked against the full-precision states for
  1,000 random states: largest relative error 7.6 × 10⁻⁶ in a particle mass, 6 × 10⁻⁸ in a
  number concentration or gas mixing ratio, 3.4 × 10⁻⁷ in the total mass; no value became zero.
- **Number concentrations** and **gas mixing ratios** are single precision, not rounded further
  (gas values below 1.2 × 10⁻³⁸ ppb, such as O1D at night, are zero).
- **Trace amounts.** The simulations leave numerical traces of species on particles, far below
  one molecule. They carry a negligible share of the mass. Define "particle contains species X"
  with a threshold, e.g. at least one molecule or at least 10⁻⁶ of the particle's mass.

## Index columns

| column | meaning |
|---|---|
| `file`, `row` | file and row of the state (in `index.parquet`) |
| `state_id` | `ENS_VARIANT_PID_SEG_K` |
| `ens`, `variant` | ensemble; `base`, `internal` or `diverse` |
| `pid`, `seg`, `k` | parcel, segment, output number in the segment |
| `sibling_of` | for a sibling, the `state_id` of its base state |
| `regime` | class of the current leg (9 classes plus `fresh_plume`) |
| `parcel_regime` | class at birth (also `aged_remote`) |
| `leg`, `depth`, `n_events` | leg number, generation depth, cloud or rain events in the segment |
| `w_airmass` | importance weight of the parcel back to the air-mass shares; empty for the strata |
| `split` | suggested split: `test` for ensembles 4, 8, 12, 16 (91,753 states), else `train` (274,969) |
| environment | `temperature` (K), `relative_humidity` (0–1), `pressure` (Pa), `height` (boundary-layer mixing height, m), `latitude` (degrees, sets the solar angle), `start_day_of_year`, `start_time_of_day` (local solar time at the parcel's start, s), `segment_time` (s since the segment start), `elapsed_time` (s since the parcel's start), `solar_zenith_angle` (rad) |
| diagnostics | `N_tot`, `N_gt10`, `N_lt100`, `N_100_1000`, `N_gt1000`, `CCN_0.1/0.3/1` (cm⁻³), `M_tot`, `PM1`, `PM2p5`, `M_<species>` (µg m⁻³, dry), `Dg_num`, `sigma_g_num`, `kappa_mean_gt50`, `kappa_std_gt50`, `chi_species`, `chi_hyg`, `chi_bc` (mixing-state indices), BC and dust or salt particle fractions (`frac_N_dust_gt200`: mineral dust at least 5% of the dry mass; `frac_N_salt_gt200`: sodium at least 1.5%; both among particles above 200 nm), `age_mean_h`, `n_comp_mean`, `n_particles`, `particle_start` |

## How the states were made

- **Model.** PartMC with MOSAIC (gas and aerosol chemistry, partitioning), coagulation,
  nucleation, dilution with a background, emissions, dry deposition of gases and of particles
  (particles: the scheme of Zhang et al., 2001, with PartMC's default parameters for crops), and
  wet removal. Time step 300 s; a replay with 60 s gives differences within the noise of the
  random seed, except a slightly wider spread of the small-particle number in continental air.
- **Parcels.** A parcel is followed through a sequence of **legs**. Each leg has an air-mass
  class (urban, polluted continental, forest, biomass burning, marine, coastal and shipping,
  dust, polar, free troposphere).
- **What comes from ERA5.** Each parcel follows one of 100,000 ten-day ERA5 back-trajectories
  of 2022: the sequence of classes, the rain events, the day and local time, and the
  temperature, humidity, pressure and mixing height along the trajectory. A state has no
  geographic position beyond its latitude.
- **What is drawn.** The dilution rate and the emissions of a leg are drawn from ranges of its
  class. The gas background is drawn per parcel (CO by latitude; separate levels for CO, ozone,
  reactive nitrogen and ammonia), and so is the organic fraction of the background aerosol.
- **Events.** Rain events (from the trajectory) and cloud events (at random times, at a rate
  of the class) last 1 to 3 hours. A rain event removes most of the activated particles and
  adds aqueous sulfate to the rest. A cloud event adds sulfate and removes nothing.
- **Partner.** During each leg the parcel is diluted with a partner, a pool state from another
  parcel. The partner is usually of the leg's class. Free-troposphere legs and births take air
  from aloft in 60% of cases, a smoke partner in 12% and a polluted one in 10%; marine and
  polar legs take a free-troposphere partner in 50% and 40% of cases and a polluted one in
  3–4%; marine legs a smoke partner in 4%. The partner's particle number is scaled down (never
  up) to a background level drawn for the class. Air from aloft is a prescribed population
  (Aitken mode with geometric standard deviation 1.9, plus an accumulation mode); it is only
  multiplied by 0.2–1 as background, not scaled to the class's level, and used unscaled as an
  initial state. Its gases enter as the drawn background plus
  half of the partner's excess over it.
- **Pool reuse.** Parcels start from, and dilute with, states of earlier parcels of the same
  ensemble (the pool), so states of all ages are present. The **generation depth** of a state
  is one more than the largest depth among the pool states that its parcel has used so far (its
  initial state and its partners), and 0 for the seed populations. The library keeps depth ≥ 2:
  earlier states still remember the seed populations.
- **Sampling of classes.** New parcels are drawn with probability proportional to the square
  root of the class's share of the air mass (boundary layer and lower free troposphere), so
  rare classes are not starved. Two strata are added at 5% of births each: **fresh plumes**
  (a single short leg near strong sources) and **aged remote** air (legs of remote classes
  only).

Air-mass shares used for the weights: free troposphere 0.63, marine 0.20, forest 0.07,
coastal and shipping 0.04, polluted continental 0.02, dust 0.02, polar 0.01, biomass burning
0.006, urban 0.001.

### Siblings

A fifth of the parcels that emit particles (6,482, the same parcels for both variants) were
replayed from their first segment with emissions, with the same history, background, partner
and random seed, but other emission composition diversity: `internal`, the particles of each
source have almost the same composition (Dirichlet concentration α₀ = 10⁴); `diverse`, the
composition varies more between particles (α₀ × 0.2). A sibling state has `sibling_of` = the
state it replays. Siblings differ from their base state mainly in the mixing state at nearly
the same bulk composition.

A replay differs from the original parcel only in the composition spread of the particles that
are emitted along the parcel. The 6 sibling states (3 per variant) whose particle masses, number
concentrations and gas mixing ratios are bit-identical to those of their base state are left
out.

## Using it

- **Splits.** Ensembles share no states, so splitting by ensemble avoids leakage through the
  pool (states of one ensemble descend from each other). Siblings are in their base's split.
- **Weights.** For statistics meant to represent the air mass, use the **base states only**,
  weight them by `w_airmass` and leave out the strata (empty weight). The siblings have the
  weight of their parcel, but they are not a random sample: only parcels with particle
  emissions have siblings. Training can use the states unweighted.

## Known limitations

The library is a training set: it is meant to span the conditions that occur, not to match how
often each occurs. Averages over the library, also with `w_airmass`, are not estimates of
atmospheric averages.

- **Gases after deposition.** Deposition is applied to the gases after each 6-hour segment,
  outside MOSAIC, so HNO3, HCl and NH3 in a saved state can be out of equilibrium with the
  particles, most in shallow mixed layers.
- **Remote air near the surface has less aerosol than ATom** (above 900 hPa, median 74
  accumulation-mode particles per cm³ and 0.43 µg m⁻³ non-refractory mass in the remote classes,
  against 130 and 0.71). We attribute this to aged smoke: 83% of these ATom samples contain more than 5%
  biomass-burning particles, and the ATom samples without smoke (87 cm⁻³, 0.39 µg m⁻³) match the
  library. The remote classes rarely mix with smoky air.
- **Too much accumulation-mode aerosol in the lower free troposphere** (650–750 hPa: 0.61 µg m⁻³
  non-refractory mass in the remote classes against 0.29 in ATom), and too many size
  distributions with two separate modes. The main cause is the air from aloft (see above): its broad
  Aitken mode puts most of its particles above 80 nm and two thirds of its mass in the
  accumulation range, and it is not scaled to the class's level. In a test with a narrower mode, one
  generation of parcels lost about three quarters of the excess number and a quarter of the excess
  mass. The two modes come about half
  from cloud events (aqueous sulfate) and half from the two-mode prescribed populations.
- **Polluted air over remote regions** is thinner and less polluted than in ATom.
- **Black carbon in remote air is low** (median 1.6–2.8 ng m⁻³ against 2.9–4.0 in ATom), and so is the
  number share of BC-containing particles.
- **Aitken number in remote air** is about half of ATom's in the median; the range is covered.
- **Emissions** come from class ranges, not from inventories.
- **Aitken number over land** has a median of about 300 cm⁻³ in the forest class, below the ARM
  sites SGP, MAO and COR (1,160–2,010); the observed range is covered. Two causes: (1) the
  comparison takes the land classes in their global shares, mostly clean forest air, while the
  air around SGP and COR is about half polluted continental; with the local class mix the
  library median is 2,060 cm⁻³ at SGP and 1,340 at COR. (2) Particle dry deposition (Zhang et
  al., 2001, crop parameters, 1.4–3.5 cm s⁻¹ at 12–40 nm) is strong, and with the shallow
  nocturnal mixing height of the forest class most Aitken particles are lost within 1–2 hours
  at night. A replay with the surface term reduced tenfold doubled the forest Aitken number.
- **Non-refractory κ limited to 0.65.** Sulfate, nitrate and ammonium all have κ 0.65 in the
  model, whatever the neutralization. OC has κ 0.001 and the SOA species 0.1.
- **Fresh and urban air is sparsely sampled.** Urban air has 0.1% of the air mass and 1,011
  base states.
- Covers the boundary layer and the lower free troposphere only, to about 550 hPa.
- Supersaturated air is not represented. Cloud and rain events are applied as removal and sulfate
  production rates and not by the humidity of the parcel. The relative humidity is below 100% in all
  states but one (`15_base_174_14_3`, 100.8%).

## Provenance and license

Data: <https://doi.org/10.5281/zenodo.25822263>. Cite this DOI and the paper that describes the library.
Code: <https://github.com/compdyn/partmc-trajlib>, archived at <https://doi.org/10.5281/zenodo.25822265>, with the exact sources of PartMC and MOSAIC in
`model/`, the settings of the scenarios in `scenlib/recipe.py`, and the program that wrote these
files in `scenlib/release.py`. The simulations ran on 17–18 December 2026 on Perlmutter (NERSC).
License: CC BY 4.0.
