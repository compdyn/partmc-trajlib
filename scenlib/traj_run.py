"""Kinematic 3-D back-trajectories from ERA5 winds, classified into environment classes.

  python -m scenlib.traj_run ERA5_DIR MAPS.npz OUT.npz [--n 100000] [--seed 1] [--no-mix]
                             [--threads 32] [--keep urban,dust,...]

Method
------
* Winds: ERA5 u, v and omega on 8 pressure levels (1000-300 hPa), 6-hourly, 1 deg
  (scenlib/traj_era5.py). Linear interpolation in longitude, latitude, pressure and time;
  below 1000 hPa the 1000 hPa wind is used.
* Integration: Heun's RK2 (predictor-corrector) backward in time with a 20 min step for 10 days,
  positions kept every 3 h (81 points, index 0 = arrival). Horizontal steps are taken on the
  sphere in Cartesian coordinates, so the poles need no special case. The vertical coordinate is
  pressure, moved by omega.
* Ground and top: a parcel pushed below the ground (p > surface pressure) is reflected
  (p -> 2 ps - p); above 300 hPa it is held at 300 hPa (counted as top hits).
* Boundary-layer turbulence (default, off with --no-mix): every 3 h, a parcel below the ERA5
  boundary-layer height at its position is put at a random level of the boundary layer, uniform
  in pressure (i.e. in mass) between the surface and the BL top. This is the well-mixed limit of
  convective mixing with a 3 h redistribution time; above the BL the motion is kinematic.
* Start points: arrival time uniform over the 3-hourly times of the year, position uniform in
  area, pressure uniform between the surface and 3 km above ground; candidates are accepted
  with probability (ps - p(3 km)) / 400 hPa, so every accepted trajectory carries the same air
  mass and statistics are air-mass weighted with equal weights.
* Height above ground from the ERA5 geopotential (interpolated linearly in ln p) less the surface
  geopotential.

Per 3-h point the output holds lon, lat, p, height above ground, BLH (instantaneous and the
largest within +-12 h at that place), sea ice, precipitation rate (mm/h; ERA5 6-h accumulation
containing the point) and the class code from scenlib.traj_classes.classify.
"""
import argparse
import datetime as dt
import os
import time

import numpy as np
import numba as nb

from . import traj_classes as tc

R_EARTH = 6.371e6
G = 9.80665
RT_SCALE = 287.0 * 285.0     # Rd * T (m2 s-2) for the hypsometric extension below 1000 hPa
P_TOP = 300e2
DT_S = 1200.0                # integration step (s)
OUT_H = 3                    # output interval (h)
BACK_H = 240                 # length of the back-trajectories (h)
START_DZ = 3000.0            # start points in the lowest START_DZ m above ground
DP_ACCEPT = 400e2            # acceptance scale (Pa), above any 0-3 km column
EPOCH = dt.datetime(1959, 1, 1)


# ------------------------------------------------------------------------------------------
# interpolation (grids: lon 0..359 step 1, lat -90..90 step 1, 6-hourly records)
@nb.njit(inline="always")
def _h(lon, lat, nlon, nlat):
    x = lon % 360.0
    i0 = int(np.floor(x))
    fx = x - i0
    i0 = i0 % nlon
    i1 = (i0 + 1) % nlon
    y = lat + 90.0
    j0 = int(np.floor(y))
    if j0 < 0:
        j0 = 0
    if j0 > nlat - 2:
        j0 = nlat - 2
    fy = y - j0
    if fy < 0.0:
        fy = 0.0
    if fy > 1.0:
        fy = 1.0
    return i0, i1, fx, j0, fy


@nb.njit(inline="always")
def _t(t, nt):
    s = t / 6.0
    n0 = int(np.floor(s))
    if n0 < 0:
        n0 = 0
    if n0 > nt - 2:
        n0 = nt - 2
    ft = s - n0
    if ft < 0.0:
        ft = 0.0
    if ft > 1.0:
        ft = 1.0
    return n0, ft


@nb.njit(inline="always")
def _bil2(a, i0, i1, fx, j0, fy):
    return ((1 - fx) * ((1 - fy) * a[i0, j0] + fy * a[i0, j0 + 1])
            + fx * ((1 - fy) * a[i1, j0] + fy * a[i1, j0 + 1]))


@nb.njit(inline="always")
def _bil3(a, n, i0, i1, fx, j0, fy):
    return ((1 - fx) * ((1 - fy) * a[n, i0, j0] + fy * a[n, i0, j0 + 1])
            + fx * ((1 - fy) * a[n, i1, j0] + fy * a[n, i1, j0 + 1]))


@nb.njit(inline="always")
def _bil4(a, n, k, i0, i1, fx, j0, fy):
    return ((1 - fx) * ((1 - fy) * a[n, k, i0, j0] + fy * a[n, k, i0, j0 + 1])
            + fx * ((1 - fy) * a[n, k, i1, j0] + fy * a[n, k, i1, j0 + 1]))


@nb.njit
def field2(a, lon, lat, t):
    """A (nt, nlon, nlat) field at a point, bilinear in space and linear in time."""
    nt, nlon, nlat = a.shape
    i0, i1, fx, j0, fy = _h(lon, lat, nlon, nlat)
    n0, ft = _t(t, nt)
    return ((1 - ft) * _bil3(a, n0, i0, i1, fx, j0, fy)
            + ft * _bil3(a, n0 + 1, i0, i1, fx, j0, fy))


@nb.njit
def _klev(p, lev):
    nl = lev.shape[0]
    if p <= lev[0]:
        return 0, 0.0
    if p >= lev[nl - 1]:
        return nl - 2, 1.0
    k = 0
    while lev[k + 1] < p:
        k += 1
    return k, (p - lev[k]) / (lev[k + 1] - lev[k])


@nb.njit
def _lin(a, n0, ft, k, fz, i0, i1, fx, j0, fy):
    s = 0.0
    for dn in range(2):
        wt = ft if dn else 1 - ft
        lo = _bil4(a, n0 + dn, k, i0, i1, fx, j0, fy)
        hi = _bil4(a, n0 + dn, k + 1, i0, i1, fx, j0, fy)
        s += wt * ((1 - fz) * lo + fz * hi)
    return s


@nb.njit
def wind(u, v, w, lev, lon, lat, p, t):
    nt, nl, nlon, nlat = u.shape
    i0, i1, fx, j0, fy = _h(lon, lat, nlon, nlat)
    n0, ft = _t(t, nt)
    k, fz = _klev(p, lev)
    return (_lin(u, n0, ft, k, fz, i0, i1, fx, j0, fy), _lin(v, n0, ft, k, fz, i0, i1, fx, j0, fy),
            _lin(w, n0, ft, k, fz, i0, i1, fx, j0, fy))


@nb.njit
def _phi_profile(z, lon, lat, t):
    nt, nl, nlon, nlat = z.shape
    i0, i1, fx, j0, fy = _h(lon, lat, nlon, nlat)
    n0, ft = _t(t, nt)
    prof = np.empty(nl)
    for k in range(nl):
        prof[k] = ((1 - ft) * _bil4(z, n0, k, i0, i1, fx, j0, fy)
                   + ft * _bil4(z, n0 + 1, k, i0, i1, fx, j0, fy))
    return prof


@nb.njit
def height_agl(z, zs, lev, lon, lat, p, t):
    """Height above ground (m) of pressure p."""
    prof = _phi_profile(z, lon, lat, t)
    nl = lev.shape[0]
    if p >= lev[nl - 1]:
        phi = prof[nl - 1] - RT_SCALE * np.log(p / lev[nl - 1])
    elif p <= lev[0]:
        phi = prof[0]
    else:
        k = 0
        while lev[k + 1] < p:
            k += 1
        f = (np.log(p) - np.log(lev[k])) / (np.log(lev[k + 1]) - np.log(lev[k]))
        phi = (1 - f) * prof[k] + f * prof[k + 1]
    nlon, nlat = zs.shape
    i0, i1, fx, j0, fy = _h(lon, lat, nlon, nlat)
    return (phi - _bil2(zs, i0, i1, fx, j0, fy)) / G


@nb.njit
def p_at_height(z, zs, lev, lon, lat, h, t):
    """Pressure (Pa) at height h above ground."""
    prof = _phi_profile(z, lon, lat, t)
    nlon, nlat = zs.shape
    i0, i1, fx, j0, fy = _h(lon, lat, nlon, nlat)
    target = _bil2(zs, i0, i1, fx, j0, fy) + G * h
    nl = lev.shape[0]
    if target <= prof[nl - 1]:
        return lev[nl - 1] * np.exp((prof[nl - 1] - target) / RT_SCALE)
    if target >= prof[0]:
        return lev[0]
    k = nl - 1
    while prof[k - 1] < target:
        k -= 1
    # target between prof[k-1] (higher) and prof[k]
    f = (prof[k - 1] - target) / (prof[k - 1] - prof[k])
    return np.exp((1 - f) * np.log(lev[k - 1]) + f * np.log(lev[k]))


@nb.njit(inline="always")
def _move(lon, lat, ue, vn, dt):
    lam = np.deg2rad(lon)
    phi = np.deg2rad(lat)
    cl, sl, cp, sp = np.cos(lam), np.sin(lam), np.cos(phi), np.sin(phi)
    x, y, zz = cp * cl, cp * sl, sp
    d = dt / R_EARTH
    x += d * (-sl * ue - sp * cl * vn)
    y += d * (cl * ue - sp * sl * vn)
    zz += d * (cp * vn)
    r = np.sqrt(x * x + y * y + zz * zz)
    return np.rad2deg(np.arctan2(y, x)) % 360.0, np.rad2deg(np.arcsin(zz / r))


@nb.njit(inline="always")
def _rand(state):
    """splitmix64: returns (uniform in [0, 1), new state)."""
    state = (state + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    zq = state
    zq = ((zq ^ (zq >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    zq = ((zq ^ (zq >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    zq = zq ^ (zq >> np.uint64(31))
    return float(zq >> np.uint64(11)) / 9007199254740992.0, state


@nb.njit(parallel=True)
def integrate(u, v, w, z, sp, blh, zs, lev, lon0, lat0, p0, t0, mix, seed):
    """Back-trajectories from (lon0, lat0, p0, t0 [h since data start]); returns 3-hourly
    lon, lat, p (Pa) and height above ground (m), shape (n, BACK_H // OUT_H + 1), and the
    number of top hits per trajectory."""
    n = lon0.shape[0]
    nout = BACK_H // OUT_H + 1
    sub = int(OUT_H * 3600 / DT_S)
    LON = np.empty((n, nout), np.float32)
    LAT = np.empty((n, nout), np.float32)
    P = np.empty((n, nout), np.float32)
    ZA = np.empty((n, nout), np.float32)
    TOP = np.zeros(n, np.int32)
    for m in nb.prange(n):
        st = np.uint64(seed) * np.uint64(1000003) + np.uint64(m)
        lon, lat, p, t = lon0[m], lat0[m], p0[m], t0[m]
        for o in range(nout):
            if o > 0:
                for s in range(sub):
                    dt = -DT_S
                    k1 = wind(u, v, w, lev, lon, lat, p, t)
                    lo1, la1 = _move(lon, lat, k1[0], k1[1], dt)
                    p1 = p + dt * k1[2]
                    t1 = t + dt / 3600.0
                    k2 = wind(u, v, w, lev, lo1, la1, p1, t1)
                    lon, lat = _move(lon, lat, 0.5 * (k1[0] + k2[0]), 0.5 * (k1[1] + k2[1]), dt)
                    p = p + dt * 0.5 * (k1[2] + k2[2])
                    t = t1
                    ps = field2(sp, lon, lat, t)
                    if p > ps:
                        p = 2 * ps - p
                        if p > ps:
                            p = ps
                    if p < P_TOP:
                        p = P_TOP
                        TOP[m] += 1
                if mix:
                    h = field2(blh, lon, lat, t)
                    za = height_agl(z, zs, lev, lon, lat, p, t)
                    if za < h:
                        ps = field2(sp, lon, lat, t)
                        ptop = p_at_height(z, zs, lev, lon, lat, h, t)
                        r, st = _rand(st)
                        p = ps - r * (ps - ptop)
            LON[m, o] = lon
            LAT[m, o] = lat
            P[m, o] = p
            ZA[m, o] = height_agl(z, zs, lev, lon, lat, p, t)
    return LON, LAT, P, ZA, TOP


@nb.njit(parallel=True)
def sample_points(sp, blh, ci, tp6, LON, LAT, T, window_h):
    """Point attributes: ps, instantaneous BLH, largest BLH within +-window_h at the place, sea
    ice, precipitation rate (mm/h) of the 6-h accumulation containing the point."""
    n, no = LON.shape
    nt = sp.shape[0]
    PS = np.empty((n, no), np.float32)
    BI = np.empty((n, no), np.float32)
    BX = np.empty((n, no), np.float32)
    CI = np.empty((n, no), np.float32)
    PR = np.empty((n, no), np.float32)
    nlon, nlat = sp.shape[1], sp.shape[2]
    for m in nb.prange(n):
        for o in range(no):
            lon, lat, t = LON[m, o], LAT[m, o], T[m, o]
            PS[m, o] = field2(sp, lon, lat, t)
            b = field2(blh, lon, lat, t)
            BI[m, o] = b
            i0, i1, fx, j0, fy = _h(lon, lat, nlon, nlat)
            r0 = int(np.ceil((t - window_h) / 6.0))
            r1 = int(np.floor((t + window_h) / 6.0))
            for r in range(max(r0, 0), min(r1, nt - 1) + 1):
                b = max(b, _bil3(blh, r, i0, i1, fx, j0, fy))
            BX[m, o] = b
            CI[m, o] = field2(ci, lon, lat, t)
            r = int(np.ceil(t / 6.0 - 1e-9))
            if r > nt - 1:
                r = nt - 1
            PR[m, o] = max(_bil3(tp6, r, i0, i1, fx, j0, fy), 0.0) * 1000.0 / 6.0
    return PS, BI, BX, CI, PR


def start_points(n, rng, sp, z, zs, lev, t_lo, t_hi):
    """Arrival points: mass-weighted in the lowest START_DZ m (equal weights by rejection)."""
    lon_l, lat_l, p_l, t_l = [], [], [], []
    got = 0
    while got < n:
        m = 4 * n
        t = rng.integers(t_lo // OUT_H, t_hi // OUT_H + 1, m) * float(OUT_H)
        lon = rng.uniform(0, 360, m)
        lat = np.rad2deg(np.arcsin(rng.uniform(-1, 1, m)))
        ps = np.array([field2(sp, lon[k], lat[k], t[k]) for k in range(m)])
        ptop = np.array([p_at_height(z, zs, lev, lon[k], lat[k], START_DZ, t[k])
                         for k in range(m)])
        keep = rng.uniform(0, 1, m) < (ps - ptop) / DP_ACCEPT
        assert np.all(ps - ptop < DP_ACCEPT)
        u = rng.uniform(0, 1, m)
        p = ps - u * (ps - ptop)
        lon_l.append(lon[keep]); lat_l.append(lat[keep]); p_l.append(p[keep]); t_l.append(t[keep])
        got += keep.sum()
    c = lambda L: np.concatenate(L)[:n]
    return c(lon_l), c(lat_l), c(p_l), c(t_l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("era5")
    ap.add_argument("maps")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-mix", action="store_true")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--keep", default="", help="comma-separated arrival classes: save only "
                    "trajectories arriving in these (supplement for rare classes)")
    a = ap.parse_args()
    if a.threads:
        nb.set_num_threads(a.threads)
    t_start = time.time()
    L = lambda n: np.load(os.path.join(a.era5, n + ".npy"))
    tim = L("time")
    lev = L("lev") * 100.0
    u, v, w, z = L("u"), L("v"), L("w"), L("z")
    sp, blh, tp6 = L("sp"), L("blh"), L("tp6")
    ci = np.nan_to_num(L("ci"), nan=0.0)
    zs = L("zs1")
    assert np.all(np.diff(tim) == 6)
    h0 = int(tim[0])
    base = int((dt.datetime(a.year, 1, 1) - EPOCH).total_seconds() // 3600) - h0
    t_lo, t_hi = base, base + 24 * (366 if a.year % 4 == 0 else 365) - OUT_H
    assert t_lo - BACK_H >= 0 and t_hi + tc.BL_WINDOW_H <= 6 * (len(tim) - 1)
    print("loaded ERA5 (%d records) in %.0f s" % (len(tim), time.time() - t_start), flush=True)
    rng = np.random.default_rng(a.seed)
    lon0, lat0, p0, t0 = start_points(a.n, rng, sp, z, zs, lev, t_lo, t_hi)
    print("start points %.0f s" % (time.time() - t_start), flush=True)
    LON, LAT, P, ZA, TOP = integrate(u, v, w, z, sp, blh, zs, lev, lon0, lat0, p0, t0,
                                     not a.no_mix, a.seed)
    print("integrated %d trajectories in %.0f s; %.2f%% hit the 300 hPa lid" %
          (a.n, time.time() - t_start, 100 * np.mean(TOP > 0)), flush=True)
    nout = LON.shape[1]
    T = (t0[:, None] - OUT_H * np.arange(nout)[None, :]).astype(np.float64)
    PS, BI, BX, CI, PR = sample_points(sp, blh, ci, tp6, LON.astype(np.float64),
                                       LAT.astype(np.float64), T, float(tc.BL_WINDOW_H))
    # classify
    maps = tc.Maps(a.maps)
    hours_abs = (T + h0).astype(np.int64)
    month = ((np.datetime64("1959-01-01T00", "h") + hours_abs.astype("timedelta64[h]"))
             .astype("datetime64[M]").astype(np.int64) % 12 + 1)
    lk = maps.lookup(LAT, LON, month)
    in_bl = ZA <= BX
    cls = tc.classify(in_bl, LAT, lk["ocean"], CI, lk["ice_sheet"], lk["dist_land"],
                      lk["ship_nox"], lk["nox"], lk["fire_bc"], lk["bare"])
    cls_inst = tc.classify(ZA <= BI, LAT, lk["ocean"], CI, lk["ice_sheet"], lk["dist_land"],
                           lk["ship_nox"], lk["nox"], lk["fire_bc"], lk["bare"])
    arr_hours = (t0 + h0).astype(np.int64)
    arr_dt = [EPOCH + dt.timedelta(hours=int(x)) for x in arr_hours]
    out = dict(lon=LON, lat=LAT, p=P, zagl=ZA, ps=PS, blh=BI, blh_max=BX, sea_ice=CI,
               precip=PR.astype(np.float32), cls=cls, cls_inst=cls_inst, in_bl=in_bl,
               top_hits=TOP, arr_hours_since_1959=arr_hours,
               arr_month=np.array([d.month for d in arr_dt], np.int8),
               arr_doy=np.array([d.timetuple().tm_yday for d in arr_dt], np.int16),
               arr_hour=np.array([d.hour for d in arr_dt], np.int8),
               weight=np.ones(a.n, np.float32))
    if a.keep:
        sel = np.isin(cls[:, 0], [tc.CODE[c] for c in a.keep.split(",")])
        out = {k: v[sel] for k, v in out.items()}
        print("kept %d trajectories arriving in %s" % (sel.sum(), a.keep), flush=True)
    np.savez_compressed(a.out, classes=np.array(tc.CLASSES), out_h=OUT_H, mixed=not a.no_mix,
                        **out)
    print("wrote %s, %.0f s" % (a.out, time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
