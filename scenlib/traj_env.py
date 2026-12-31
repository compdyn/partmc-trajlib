"""Temperature, humidity, pressure and mixing height along the trajectories of the bank.

  python -m scenlib.traj_env TRAJ_DIR [--out FILE] [--tmp DIR] [--workers 32]

Reads the trajectories (traj_run_2022.npz and traj_run_2022_supp.npz, in the order of the bank
traj_bank_2022.npz) and the ERA5 grids of traj_era5 in TRAJ_DIR/era5, downloads temperature and
specific humidity from the same public 1-degree copy of ERA5 (about 6 GB in --tmp, deleted at the
end) and interpolates them linearly in time, pressure, latitude and longitude. The rows of the
output are those of the bank and its columns the 3-hourly points back from the arrival. Used with
the recipe setting env = "traj". One CPU node, about 2 minutes.
"""
import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import traj_era5 as E


def relative_humidity(t, q, p_hpa):
    """RH over liquid water (0-1) from temperature (K), specific humidity and pressure (hPa)."""
    es = 611.2 * 10 ** (7.45 * (t - 273.15) / (t - 38.0))       # as PartMC computes it
    return q * p_hpa * 100.0 / (0.622 + 0.378 * q) / es


def interpolate(a, hours, p, lat, lon, time, lev):
    """Values of a (time, level, lon 0..359, lat -90..90) at points, multilinear. Below the
    lowest level the profile is extended by up to a tenth of a layer."""
    ft = np.clip((hours - time[0]) / 6.0, 0, len(time) - 1.001)
    fy, x = np.clip(lat + 90.0, 0, 179.999), lon % 360.0
    it, iy, ix = ft.astype(int), fy.astype(int), np.floor(x).astype(int)
    ip = np.clip(np.searchsorted(lev, p) - 1, 0, len(lev) - 2)
    wt, wy, wx = ft - it, fy - iy, x - ix
    wp = np.clip((p - lev[ip]) / (lev[ip + 1] - lev[ip]), 0, 1.1)
    out = 0.0
    for dt, ct in ((0, 1 - wt), (1, wt)):
        for dp, cp in ((0, 1 - wp), (1, wp)):
            for dy, cy in ((0, 1 - wy), (1, wy)):
                for dx, cx in ((0, 1 - wx), (1, wx)):
                    out = out + ct * cp * cy * cx * a[it + dt, ip + dp, (ix + dx) % 360, iy + dy]
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj")
    ap.add_argument("--out")
    ap.add_argument("--tmp")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    era = lambda n: np.load(os.path.join(a.traj, "era5", n + ".npy"))
    time, lev = era("time"), era("lev")
    meta = E.zmeta(E.STORE1)
    i0, i1 = time[0] // 6, time[-1] // 6
    levels = list(E.read_small(E.STORE1, meta, "level"))
    keep = [levels.index(x) for x in lev.astype(int)]
    runs = [np.load(os.path.join(a.traj, f)) for f in ("traj_run_2022.npz",
                                                       "traj_run_2022_supp.npz")]
    bank = np.load(os.path.join(a.traj, "traj_bank_2022.npz"))
    get = lambda k: np.concatenate([r[k] for r in runs])
    lat, lon, p, cls = get("lat"), get("lon"), get("p"), get("cls")
    if np.median(p) > 2000.0:
        p = p / 100.0
    assert np.array_equal(cls, bank["cls"]), "the runs are not in the order of the bank"
    assert np.allclose(lat[:, 0], bank["arr_lat"]), "the first point is not the arrival"
    hours = get("arr_hours_since_1959")[:, None] - np.arange(p.shape[1]) * int(runs[0]["out_h"])
    val = {}
    with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
        for name, var in (("t", "temperature"), ("q", "specific_humidity")):
            z = meta[var + "/.zarray"]
            ch = z["chunks"][0]
            grid = np.lib.format.open_memmap(
                os.path.join(tmp, name + ".npy"), mode="w+", dtype=np.float32,
                shape=(len(time), len(lev)) + tuple(z["shape"][2:]))

            def work(c):
                b = E.read_chunk(E.STORE1, meta, var, [c, 0, 0, 0])[:, keep]
                g = np.arange(c * ch, (c + 1) * ch)
                s = (g >= i0) & (g <= i1)
                grid[g[s] - i0] = b[s]

            with ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(work, range(i0 // ch, i1 // ch + 1)))
            val[name] = interpolate(grid, hours, p, lat, lon, time, lev)
            print(name, "done", flush=True)
            del grid
    out = a.out or os.path.join(a.traj, "traj_env_2022.npz")
    np.savez_compressed(out, temp=val["t"], p_hpa=p.astype(np.float32),
                        rh=relative_humidity(val["t"], np.maximum(val["q"], 0), p)
                        .astype(np.float32),
                        blh=get("blh").astype(np.float32), cls=cls, classes=runs[0]["classes"])
    print("wrote", out)


if __name__ == "__main__":
    main()
