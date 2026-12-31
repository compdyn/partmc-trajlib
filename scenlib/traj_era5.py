"""Download the ERA5 fields for the back-trajectory statistics (scenlib/traj_*.py).

  python -m scenlib.traj_era5 OUTDIR [--start 2021-12-20] [--end 2023-01-01T18] [--workers 16]

Source: the public ERA5 copies of WeatherBench 2 (Rasp et al. 2024, JAMES,
doi:10.1029/2023MS004019) on Google Cloud Storage, read anonymously over HTTPS (no account):

  gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr
      6-hourly ERA5, conservatively regridded to 1 deg (lat -90..90, lon 0..359), 13 pressure
      levels; we keep 1000, 925, 850, 700, 600, 500, 400, 300 hPa
  gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721.zarr
      the native 0.25 deg grid, used only for static surface fields

The Zarr chunks are Blosc(LZ4, byte shuffle); they are decoded here with the `lz4` module and
numpy, so neither zarr nor numcodecs is needed.

Output (numpy .npy, float32, memory-mappable), in OUTDIR:
  time.npy                  hours since 1959-01-01 (int64), shape (nt,)
  lev.npy                   pressure levels (hPa), shape (nlev,), increasing (300 ... 1000)
  lat1.npy, lon1.npy        1 deg grid (lat increasing -90..90, lon 0..359)
  u.npy v.npy w.npy z.npy   (nt, nlev, nlon, nlat): u, v (m s-1), w = omega (Pa s-1),
                            z = geopotential (m2 s-2)
  blh.npy sp.npy ci.npy tp6.npy   (nt, nlon, nlat): boundary-layer height (m), surface
                            pressure (Pa), sea-ice cover (0-1), precipitation over the 6 h
                            ending at the time (m)
  lsm1.npy zs1.npy          (nlon, nlat) land-sea mask and surface geopotential, 1 deg
  q_lat.npy q_lon.npy       0.25 deg grid (as stored: lat 90..-90, lon 0..359.75)
  q_lsm.npy q_cvh.npy q_cvl.npy q_lake.npy q_zs.npy   (nlat, nlon) 0.25 deg static fields
  q_sd_jan.npy q_sd_jul.npy snow depth (m w.e.) on 1 Jan and 1 Jul 00 UTC, 0.25 deg
"""
import argparse
import datetime as dt
import json
import os
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BASE = "https://storage.googleapis.com/weatherbench2/datasets/era5/"
STORE1 = BASE + "1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr"
STOREQ = BASE + "1959-2023_01_10-wb13-6h-1440x721.zarr"
EPOCH = dt.datetime(1959, 1, 1)
KEEP_LEVELS = (300, 400, 500, 600, 700, 850, 925, 1000)
PL = {"u": "u_component_of_wind", "v": "v_component_of_wind", "w": "vertical_velocity",
      "z": "geopotential"}
SL = {"blh": "boundary_layer_height", "sp": "surface_pressure", "ci": "sea_ice_cover",
      "tp6": "total_precipitation_6hr"}


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def blosc_decode(buf):
    """Decode a Blosc1 frame compressed with LZ4 (with or without byte shuffle)."""
    import lz4.block
    flags, typesize = buf[2], buf[3]
    nbytes, blocksize, _ = struct.unpack_from("<iii", buf, 4)
    if flags & 0x2:                                   # stored uncompressed
        return bytes(buf[16:16 + nbytes])
    if (flags >> 5) & 0x7 != 1:
        raise ValueError("only LZ4 Blosc frames are supported")
    nblocks = (nbytes + blocksize - 1) // blocksize
    starts = struct.unpack_from("<%di" % nblocks, buf, 16)
    out = bytearray(nbytes)
    dont_split = bool(flags & 0x10)
    for b in range(nblocks):
        bsize = min(blocksize, nbytes - b * blocksize)
        leftover = bsize != blocksize
        split = (not dont_split and typesize <= 16 and blocksize // typesize >= 128
                 and not leftover)
        nsplits = typesize if split else 1
        neblock = bsize // nsplits
        pos = starts[b]
        parts = []
        for _ in range(nsplits):
            cs = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            if cs == neblock:
                parts.append(bytes(buf[pos:pos + cs]))
            else:
                parts.append(lz4.block.decompress(bytes(buf[pos:pos + cs]),
                                                  uncompressed_size=neblock))
            pos += cs
        blk = b"".join(parts)
        if flags & 0x1 and typesize > 1:              # undo the byte shuffle
            n = bsize // typesize
            a = np.frombuffer(blk[:n * typesize], np.uint8).reshape(typesize, n).T
            blk = a.tobytes() + blk[n * typesize:]
        out[b * blocksize:b * blocksize + bsize] = blk
    return bytes(out)


def zmeta(store):
    return json.loads(get(store + "/.zmetadata"))["metadata"]


def read_chunk(store, meta, var, idx):
    a = meta[var + "/.zarray"]
    raw = blosc_decode(get(store + "/" + var + "/" + ".".join(str(i) for i in idx)))
    shape = [c for c in a["chunks"]]
    arr = np.frombuffer(raw, a["dtype"])
    return arr.reshape(shape)


def read_small(store, meta, var):
    """Read an array stored in a single chunk."""
    a = meta[var + "/.zarray"]
    return read_chunk(store, meta, var, [0] * len(a["shape"]))[tuple(slice(0, s)
                                                                       for s in a["shape"])]


def hours(t):
    return int((t - EPOCH).total_seconds() // 3600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--start", default="2021-12-20T00")
    ap.add_argument("--end", default="2023-01-01T18")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    out = lambda n: os.path.join(a.outdir, n)
    m1 = zmeta(STORE1)
    t0 = hours(dt.datetime.fromisoformat(a.start))
    t1 = hours(dt.datetime.fromisoformat(a.end))
    i0, i1 = t0 // 6, t1 // 6           # 6-hourly index; checked against the time array below
    tch = m1["time/.zarray"]["chunks"][0]
    tvals = np.concatenate([read_chunk(STORE1, m1, "time", [c])
                            for c in range(i0 // tch, i1 // tch + 1)])
    tvals = tvals[i0 - (i0 // tch) * tch:i1 - (i0 // tch) * tch + 1]
    assert tvals[0] == t0 and tvals[-1] == t1 and np.all(np.diff(tvals) == 6), tvals[:3]
    nt = len(tvals)
    np.save(out("time.npy"), tvals)
    lev_all = read_small(STORE1, m1, "level")
    kl = [int(np.where(lev_all == L)[0][0]) for L in KEEP_LEVELS]
    np.save(out("lev.npy"), np.array(KEEP_LEVELS, dtype=np.float64))
    lat = read_small(STORE1, m1, "latitude")
    lon = read_small(STORE1, m1, "longitude")
    np.save(out("lat1.npy"), lat)
    np.save(out("lon1.npy"), lon)
    print("1 deg grid: lat %g..%g (%d), lon %g..%g (%d), levels %s, %d times" %
          (lat[0], lat[-1], len(lat), lon[0], lon[-1], len(lon), list(lev_all), nt), flush=True)
    for name, var in (("lsm1", "land_sea_mask"), ("zs1", "geopotential_at_surface")):
        np.save(out(name + ".npy"), read_small(STORE1, m1, var).astype(np.float32))

    ch = m1[PL["u"] + "/.zarray"]["chunks"][0]
    jobs = []
    arrays = {}
    for name, var in list(PL.items()) + list(SL.items()):
        shape = m1[var + "/.zarray"]["shape"]
        fn = out(name + ".npy")
        done_fn = fn + ".done"
        if os.path.exists(done_fn):
            continue
        sh = (nt, len(kl)) + tuple(shape[2:]) if len(shape) == 4 else (nt,) + tuple(shape[1:])
        arrays[name] = np.lib.format.open_memmap(fn, mode="w+", dtype=np.float32, shape=sh)
        for c in range(i0 // ch, i1 // ch + 1):
            jobs.append((name, var, c))
    print("%d chunks to fetch" % len(jobs), flush=True)

    def work(job):
        name, var, c = job
        nd = len(m1[var + "/.zarray"]["shape"])
        blk = read_chunk(STORE1, m1, var, [c] + [0] * (nd - 1))
        if nd == 4:
            blk = blk[:, kl]
        g = np.arange(c * ch, (c + 1) * ch)
        sel = (g >= i0) & (g <= i1)
        arrays[name][g[sel] - i0] = blk[sel]
        return len(blk.tobytes())

    nbytes = 0
    tstart = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for k, n in enumerate(ex.map(work, jobs)):
            nbytes += n
            if k % 100 == 0:
                print("%d/%d chunks, %.1f GB decoded, %.0f s" %
                      (k + 1, len(jobs), nbytes / 1e9, time.time() - tstart), flush=True)
    for name, arr in arrays.items():
        arr.flush()
        open(out(name + ".npy") + ".done", "w").close()

    mq = zmeta(STOREQ)
    np.save(out("q_lat.npy"), read_small(STOREQ, mq, "latitude"))
    np.save(out("q_lon.npy"), read_small(STOREQ, mq, "longitude"))
    for name, var in (("q_lsm", "land_sea_mask"), ("q_cvh", "high_vegetation_cover"),
                      ("q_cvl", "low_vegetation_cover"), ("q_lake", "lake_cover"),
                      ("q_zs", "geopotential_at_surface")):
        np.save(out(name + ".npy"), read_small(STOREQ, mq, var).astype(np.float32))
    for name, day in (("q_sd_jan", "2022-01-01"), ("q_sd_jul", "2022-07-01")):
        i = hours(dt.datetime.fromisoformat(day)) // 6
        np.save(out(name + ".npy"), read_chunk(STOREQ, mq, "snow_depth", [i, 0, 0])[0]
                .astype(np.float32))
    print("done", flush=True)


if __name__ == "__main__":
    main()
