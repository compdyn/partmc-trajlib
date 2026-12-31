"""Resample real environment histories (class and rain sequences) for parcels.

The bank (scenlib/traj_stats.py, from ERA5 back-trajectories of 2022) holds, for each of N
trajectories arriving in the lowest 3 km (equal air-mass weights), the environment class every
3 h over the 10 days before arrival and wet flags. A parcel of a given regime and season draws
one trajectory that arrives in that class in that season and follows its history forward in
time, so class changes, episode lengths, rain and the absence of some classes are those of real
air.

    from scenlib.traj_bank import Bank
    bank = Bank()                                   # default path: scenlib.paths.TRAJ
    h = bank.draw("marine", season="DJF", rng=rng, hours=96, min_episode_h=12)
    h["classes"]   # 16 class names for the 6-h segments [-96,-90), ..., [-6, 0) h
    h["wet"]       # 16 booleans: rain event in that segment (reset the parcel)
    h["episodes"]  # [(class, t_start_h, t_end_h), ...] runs of equal class

The segment class is the class at the segment's end (so the last segment has the arrival class);
a segment is wet if its midpoint or end point is wet (the ERA5 precipitation is a 6-h
accumulation, so this means rain in the 6-h window(s) around the segment).

Strata that are not geographic classes are mapped onto arrival classes (STRATA): an aged_remote
parcel draws marine, polar or free-tropospheric air with no land contact in the last 4 days;
a fresh_plume parcel draws air arriving over land (urban, polluted continental, forest, biomass
burning).
"""
import os

import numpy as np

from . import paths

DEFAULT_BANK = os.environ.get("SCENLIB_TRAJ_BANK", os.path.join(paths.TRAJ, "traj_bank_2022.npz"))
# temperature, relative humidity, pressure and mixing height along the same trajectories
# (scenlib/traj_env.py); used with the recipe setting env = "traj"
DEFAULT_ENV = os.environ.get("SCENLIB_TRAJ_ENV", os.path.join(paths.TRAJ, "traj_env_2022.npz"))
SEASONS = ("DJF", "MAM", "JJA", "SON")
LAND = ("urban", "polluted_continental", "forest", "biomass_burning", "dust")
STRATA = {
    "aged_remote": dict(arrive=("marine", "polar", "free_troposphere"), no_land_h=96),
    "fresh_plume": dict(arrive=("urban", "polluted_continental", "forest", "biomass_burning")),
}


def season_of_day(day_of_year):
    """Calendar season index (0 DJF, 1 MAM, 2 JJA, 3 SON) of a day of year (1-366)."""
    import datetime as dt
    m = (dt.date(2022, 1, 1) + dt.timedelta(days=int(day_of_year) - 1)).month
    return (m % 12) // 3


class Bank:
    def __init__(self, path=DEFAULT_BANK, wet_threshold=0.1):
        d = np.load(path)
        self.classes = [str(c) for c in d["classes"]]
        self.code = {c: i for i, c in enumerate(self.classes)}
        self.out_h = int(d["out_h"])
        self.cls = d["cls"]
        self.wet = d["wet01"] if wet_threshold == 0.1 else (
            d["wet05"] if wet_threshold == 0.5 else
            d["low"] & (d["precip"].astype(np.float32) > wet_threshold))
        self.arr_class = d["arr_class"]
        self.arr_season = d["arr_season"]
        self.weight = d["weight"].astype(float)
        self.main = d["main"] if "main" in d.files else np.ones(len(self.cls), bool)
        self.meta = {k: d[k] for k in ("arr_lat", "arr_lon", "arr_month", "arr_doy", "arr_hour",
                                       "arr_p_hpa", "arr_zagl")}
        self.env = None
        land = np.isin(self.cls, [self.code[c] for c in LAND])
        nl = land.any(axis=1)
        k = np.where(nl, land.argmax(axis=1), self.cls.shape[1])
        self.hours_since_land = k * self.out_h

    def candidates(self, regime, season=None):
        """Indices of trajectories that may serve a parcel of this regime (and season)."""
        if regime in STRATA:
            s = STRATA[regime]
            m = np.isin(self.arr_class, [self.code[c] for c in s["arrive"]])
            if "no_land_h" in s:
                m &= self.hours_since_land > s["no_land_h"]
        else:
            m = self.arr_class == self.code[regime]
        if season is not None:
            si = SEASONS.index(season) if isinstance(season, str) else int(season)
            m &= self.arr_season == si
        return np.where(m)[0]

    def load_env(self, path=DEFAULT_ENV):
        """Read the environment along the trajectories; its rows are those of the bank."""
        d = np.load(path)
        assert np.array_equal(d["cls"], self.cls), "the environment is not of this bank"
        self.env = {k: d[k] for k in ("temp", "rh", "p_hpa", "blh")}

    def leg_env(self, index, h_end, h_start):
        """Environment of trajectory `index` from h_start to h_end hours before arrival: mean
        temperature (K), relative humidity and pressure (Pa), lowest and highest mixing
        height (m)."""
        s = slice(int(h_end // self.out_h), int(h_start // self.out_h) + 1)
        e = {k: v[index, s] for k, v in self.env.items()}
        return dict(temp=float(e["temp"].mean()), rh=float(e["rh"].mean()),
                    pressure=100.0 * float(e["p_hpa"].mean()),
                    h_low=float(e["blh"].min()), h_high=float(e["blh"].max()))

    def draw(self, regime, season=None, rng=None, hours=240, step_h=6, index=None,
             min_episode_h=0):
        """One history ending at arrival in `regime`, forward in time, `hours` long (<= 240).

        min_episode_h: episodes shorter than this (except the last, which has the arrival
        class) are merged into the episode before them (the first into the one after), which
        removes flicker between neighbouring classes (e.g. coast and open sea) and so reduces
        partner changes; rain flags are kept."""
        rng = rng or np.random.default_rng()
        if index is None:
            idx = self.candidates(regime, season)
            if len(idx) == 0:
                idx = self.candidates(regime)
            w = self.weight[idx]
            index = int(idx[rng.choice(len(idx), p=w / w.sum())])
        st = step_h // self.out_h                    # points per segment
        nseg = int(hours // step_h)
        kmax = self.cls.shape[1] - 1
        assert nseg * st <= kmax, "histories are at most %d h" % (kmax * self.out_h)
        codes, wet = [], []
        for j in range(nseg, 0, -1):                 # segment [-j*step, -(j-1)*step)
            k_end = (j - 1) * st
            k_mid = k_end + st // 2
            codes.append(int(self.cls[index, k_end]))
            wet.append(bool(self.wet[index, k_mid] or self.wet[index, k_end]))
        times = [-(nseg - j) * step_h for j in range(nseg)]   # segment start times (h)

        def rle(cs):
            out, s0 = [], 0
            for j in range(1, len(cs) + 1):
                if j == len(cs) or cs[j] != cs[s0]:
                    out.append([cs[s0], s0, j - s0])
                    s0 = j
            return out

        if min_episode_h > 0:
            while True:
                r = rle(codes)
                short = [k for k in range(len(r) - 1) if r[k][2] * step_h < min_episode_h]
                if not short or len(r) == 1:
                    break
                k = short[0]
                new = r[k - 1][0] if k > 0 else r[k + 1][0]
                for j in range(r[k][1], r[k][1] + r[k][2]):
                    codes[j] = new
        eps = [(self.classes[c], times[s0], times[s0] + n * step_h) for c, s0, n in rle(codes)]
        return dict(index=index, classes=[self.classes[c] for c in codes], codes=codes,
                    wet=wet, t_start_h=times, episodes=eps,
                    **{k: v[index].item() for k, v in self.meta.items()})


if __name__ == "__main__":
    import sys
    b = Bank(*sys.argv[1:2])
    print("bank: %d histories (%d main); per arrival class: %s" % (
        len(b.cls), b.main.sum(), ", ".join("%s %d" % (c, (b.arr_class == i).sum())
                                            for i, c in enumerate(b.classes))))
    rng = np.random.default_rng(1)
    for r in ("marine", "urban", "polar", "dust", "aged_remote", "fresh_plume"):
        for mh in (0, 12):
            h = b.draw(r, season="JJA", rng=rng, hours=96, min_episode_h=mh)
            print(r, "min_episode_h=%d" % mh, "arrival %.1f %.1f" % (h["arr_lat"], h["arr_lon"]),
                  h["episodes"], "wet at", [t for t, x in zip(h["t_start_h"], h["wet"]) if x])
