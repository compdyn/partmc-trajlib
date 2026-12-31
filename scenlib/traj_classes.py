"""Environment classes of back-trajectory points: surface maps and the classification rule.

  python -m scenlib.traj_classes maps ERA5_DIR EMIS_RAW_DIR OUT.npz

builds the static and monthly surface maps on the ERA5 0.25 deg grid (lat increasing):
  ocean        sea (ERA5 land-sea mask < 0.5 and lake cover < 0.5); lakes count as land
  dist_land    distance from a sea point to the nearest land point (km), 0 on land
  nox          anthropogenic NOx flux, EDGAR v8.1 2022, sum of the 8 monthly sector groups,
               annual mean (kg m-2 s-1; includes ships and aviation, which TRANSPORT holds)
  ship_nox     EDGAR v8.1 2022 TNR_Ship NOx (kg m-2 s-1)
  fire_bc      (12, ...) QFED v2.6 daily BC fire emissions, monthly means of 2022 (kg m-2 s-1)
  bare         bare fraction of land, 1 - high - low vegetation cover (ERA5)
  ice_sheet    land with ERA5 snow depth >= ICE_SHEET_SD on both 1 Jan and 1 Jul 2022 (ERA5
               holds glacier points at 10 m w.e.)
The 0.1 deg EDGAR and QFED grids are averaged onto the 0.25 deg cells whose centre is nearest.

`classify` is the single rule that turns point attributes into class codes; all thresholds are
the named constants below.
"""
import glob
import os
import sys

import numpy as np

CLASSES = ["urban", "polluted_continental", "forest", "biomass_burning", "marine",
           "coastal_shipping", "dust", "polar", "free_troposphere"]
CODE = {c: i for i, c in enumerate(CLASSES)}
LAND_CLASSES = ("urban", "polluted_continental", "forest", "biomass_burning", "dust")
ANTHRO_CLASSES = ("urban", "polluted_continental")

# --- classification thresholds (see classify) --------------------------------------------
BL_WINDOW_H = 12          # a point is in the boundary layer if its height above ground is below
                          # the largest ERA5 BLH at its location within +-BL_WINDOW_H hours, so
                          # that the nocturnal residual layer counts as boundary-layer air
POLAR_LAT = 60.0          # |lat| (deg) poleward of which sea ice and ice sheets are "polar"
SEA_ICE_MIN = 0.15        # sea-ice cover (0-1) that makes a sea point polar
ICE_SHEET_SD = 5.0        # snow depth (m water equivalent) on 1 Jan and 1 Jul: ice sheet
COAST_KM = 250.0          # sea points within this distance of land are coastal_shipping
SHIP_NOX = 2e-12          # ... and so are sea points with EDGAR ship NOx above this
                          # (kg m-2 s-1, about 0.06 t NOx km-2 yr-1: the main shipping lanes)
URBAN_NOX = 3e-10         # land: anthropogenic NOx above this (about 10 t km-2 yr-1) is urban
POLLUTED_NOX = 1.5e-11    # ... above this (about 0.5 t km-2 yr-1) polluted_continental
FIRE_BC = 3e-12           # land: QFED fire BC flux, monthly mean, above this (about 0.1 t BC
                          # km-2 yr-1, comparable to the anthropogenic BC of polluted rural land)
                          # is biomass_burning
BARE_MIN = 0.5            # land: bare fraction above this (desert, semi-desert) is dust ...
DUST_MAX_LAT = 55.0       # ... equatorward of this |lat| (deg), excluding polar deserts
# Rain: a point is wet if the parcel is in the boundary layer or below WET_P_MIN, and the
# grid-box precipitation rate (ERA5, mean over the 6 h containing the point) is above the
# threshold. Thresholds tried: 0.1 and 0.5 mm/h.
WET_P_MIN = 700e2         # Pa
WET_THRESHOLDS = (0.1, 0.5)   # mm/h


def classify(in_bl, lat, ocean, sea_ice, ice_sheet, dist_land, ship_nox, nox, fire_bc, bare):
    """Return class codes (uint8) for points, all arguments arrays of the same shape.

    Rules, first match wins:
      1. not in the boundary layer                         -> free_troposphere
      2. |lat| >= POLAR_LAT and (sea with sea ice >= SEA_ICE_MIN, or ice sheet) -> polar
      3. sea: within COAST_KM of land or ship NOx >= SHIP_NOX -> coastal_shipping, else marine
      4. land: NOx >= URBAN_NOX                            -> urban
               fire BC (this month) >= FIRE_BC             -> biomass_burning
               bare fraction >= BARE_MIN, |lat| < DUST_MAX_LAT -> dust
               NOx >= POLLUTED_NOX                         -> polluted_continental
               otherwise                                   -> forest (clean vegetated land,
                                                              including tundra and grassland)
    """
    c = np.full(np.shape(in_bl), CODE["forest"], dtype=np.uint8)
    land = ~ocean
    c[land & (nox >= POLLUTED_NOX)] = CODE["polluted_continental"]
    c[land & (bare >= BARE_MIN) & (np.abs(lat) < DUST_MAX_LAT) & ~ice_sheet] = CODE["dust"]
    c[land & (fire_bc >= FIRE_BC)] = CODE["biomass_burning"]
    c[land & (nox >= URBAN_NOX)] = CODE["urban"]
    c[ocean] = CODE["marine"]
    c[ocean & ((dist_land <= COAST_KM) | (ship_nox >= SHIP_NOX))] = CODE["coastal_shipping"]
    polar = (np.abs(lat) >= POLAR_LAT) & ((ocean & (sea_ice >= SEA_ICE_MIN)) | ice_sheet)
    c[polar] = CODE["polar"]
    c[~in_bl] = CODE["free_troposphere"]
    return c


def wet_flags(p, in_bl, precip, threshold):
    """Wet points: in the boundary layer or below WET_P_MIN (p in Pa), rate > threshold (mm/h)."""
    return (in_bl | (p >= WET_P_MIN)) & (precip > threshold)


# --- surface maps -------------------------------------------------------------------------
class Maps:
    """Surface maps on a regular 0.25 deg grid (lat ascending from -90, lon from 0)."""

    def __init__(self, path):
        d = np.load(path)
        self.d = {k: d[k] for k in d.files}
        self.lat0 = float(self.d["lat"][0])
        self.dlat = float(self.d["lat"][1] - self.d["lat"][0])
        self.dlon = float(self.d["lon"][1] - self.d["lon"][0])
        self.nlat = len(self.d["lat"])
        self.nlon = len(self.d["lon"])

    def index(self, lat, lon):
        j = np.clip(np.rint((lat - self.lat0) / self.dlat).astype(np.int64), 0, self.nlat - 1)
        i = np.rint(np.mod(lon, 360.0) / self.dlon).astype(np.int64) % self.nlon
        return j, i

    def lookup(self, lat, lon, month):
        """Static map values at points; month (1-12, array) selects the fire map."""
        j, i = self.index(lat, lon)
        out = {k: self.d[k][j, i] for k in ("ocean", "dist_land", "nox", "ship_nox", "bare",
                                             "ice_sheet")}
        out["fire_bc"] = self.d["fire_bc"][np.asarray(month) - 1, j, i]
        return out


def _to_quarter(field, lat01, lon01, nlat, nlon, lat0):
    """Average a 0.1 deg field (lat, lon) onto the 0.25 deg cells with the nearest centre."""
    j = np.clip(np.rint((lat01 - lat0) / 0.25).astype(np.int64), 0, nlat - 1)
    i = np.rint(np.mod(lon01, 360.0) / 0.25).astype(np.int64) % nlon
    J, I = np.meshgrid(j, i, indexing="ij")
    w = np.broadcast_to(np.cos(np.deg2rad(lat01))[:, None], field.shape)
    k = (J * nlon + I).ravel()
    num = np.bincount(k, (field * w).ravel(), nlat * nlon)
    den = np.bincount(k, w.ravel(), nlat * nlon)
    return (num / np.maximum(den, 1e-30)).reshape(nlat, nlon).astype(np.float32)


def build_maps(era5_dir, raw, out):
    import netCDF4
    from scipy.spatial import cKDTree
    e = lambda n: np.load(os.path.join(era5_dir, n + ".npy"))
    lat, lon = e("q_lat"), e("q_lon")
    flip = lat[0] > lat[-1]
    fix = (lambda a: a[::-1]) if flip else (lambda a: a)
    lat = fix(lat)
    lsm, lake = fix(e("q_lsm")), fix(e("q_lake"))
    cvh, cvl = fix(e("q_cvh")), fix(e("q_cvl"))
    sd = np.minimum(fix(e("q_sd_jan")), fix(e("q_sd_jul")))
    nlat, nlon = len(lat), len(lon)
    ocean = (lsm < 0.5) & (lake < 0.5)
    land = ~ocean
    ice_sheet = land & (sd >= ICE_SHEET_SD)
    bare = np.where(land, np.clip(1.0 - cvh - cvl, 0, 1), 0).astype(np.float32)
    # distance to land
    LA, LO = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    xyz = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1)
    tree = cKDTree(xyz[land])
    dist = np.zeros((nlat, nlon), np.float32)
    chord, _ = tree.query(xyz[ocean], k=1, workers=-1)
    dist[ocean] = 2 * 6371.0 * np.arcsin(np.minimum(chord / 2, 1.0))
    # EDGAR
    nox = None
    for f in sorted(glob.glob(os.path.join(raw, "edgar_m", "*_NOx_2022_bkl_*_flx.nc"))):
        with netCDF4.Dataset(f) as d:
            a = np.asarray(d["fluxes"][:], dtype=np.float64).mean(axis=0)
            la, lo = d["lat"][:], d["lon"][:]
        nox = a if nox is None else nox + a
    nox_q = _to_quarter(nox, la, lo, nlat, nlon, lat[0])
    with netCDF4.Dataset(os.path.join(raw, "edgar", "v8.1_FT2022_AP_NOx_2022_TNR_Ship_flx.nc")) as d:
        ship_q = _to_quarter(np.asarray(d["fluxes"][:], np.float64), d["lat"][:], d["lon"][:],
                             nlat, nlon, lat[0])
    # QFED fires
    fire = np.zeros((12, nlat, nlon), np.float32)
    for m in range(1, 13):
        fs = sorted(glob.glob(os.path.join(raw, "qfed", "qfed2.emis_bc.061.2022%02d??.nc4" % m)))
        acc = None
        for f in fs:
            with netCDF4.Dataset(f) as d:
                a = np.asarray(d["biomass"][0].filled(0.0), np.float64)
                la, lo = d["lat"][:], d["lon"][:]
            a[a > 1e10] = 0.0
            acc = a if acc is None else acc + a
        fire[m - 1] = _to_quarter(acc / len(fs), la, lo, nlat, nlon, lat[0])
        print("fire month %d: %d days" % (m, len(fs)), flush=True)
    np.savez_compressed(out, lat=lat, lon=lon, ocean=ocean, dist_land=dist, nox=nox_q,
                        ship_nox=ship_q, fire_bc=fire, bare=bare, ice_sheet=ice_sheet,
                        lsm=lsm.astype(np.float32))
    # area shares of the land classes under the thresholds (for the summary)
    area = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
    la_ = area[land].sum()
    LAT2 = np.abs(lat)[:, None] * np.ones((1, nlon))
    print("land area shares: urban %.4f, polluted %.4f, dust (bare>=%.2f) %.4f, ice sheet %.4f" % (
        area[land & (nox_q >= URBAN_NOX)].sum() / la_,
        area[land & (nox_q >= POLLUTED_NOX) & (nox_q < URBAN_NOX)].sum() / la_, BARE_MIN,
        area[land & (bare >= BARE_MIN) & (LAT2 < DUST_MAX_LAT) & ~ice_sheet].sum() / la_,
        area[ice_sheet].sum() / la_))
    for m in range(12):
        print("month %d: fire share of land %.4f (%.4f at 3x the threshold)" % (
            m + 1, area[land & (fire[m] >= FIRE_BC)].sum() / la_,
            area[land & (fire[m] >= 3 * FIRE_BC)].sum() / la_))
    oa = area[ocean].sum()
    print("sea area shares: coastal (dist) %.4f, ship lanes %.4f, coastal_shipping %.4f" % (
        area[ocean & (dist <= COAST_KM)].sum() / oa, area[ocean & (ship_q >= SHIP_NOX)].sum() / oa,
        area[ocean & ((dist <= COAST_KM) | (ship_q >= SHIP_NOX))].sum() / oa))
    for q in (50, 75, 90, 95, 99, 99.9):
        print("land NOx p%g %.3g; ship NOx (sea) p%g %.3g; fire BC (land, Aug) p%g %.3g" % (
            q, np.percentile(nox_q[land & ~ice_sheet], q), q, np.percentile(ship_q[ocean], q),
            q, np.percentile(fire[7][land], q)))


if __name__ == "__main__":
    if sys.argv[1] == "maps":
        build_maps(*sys.argv[2:5])
