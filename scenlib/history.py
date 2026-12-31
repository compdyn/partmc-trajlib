"""Parcel histories: legs of environment classes, and rain and cloud events.

A history is what a parcel meets in its life. It is a list of legs, each with
  regime   the environment class (a key of regimes.REGIMES)
  seg0     its first segment, n_seg its number of segments
and, per segment, a list of events (rain or cloud), each with
  t0, t1   start and end (s from the segment start)
  supersat cloud supersaturation; rate_act, rate_int, rate_aq, rate_gas (s-1)

traj_legs resamples a real history from the ERA5 trajectory bank (traj_bank.py): the classes
of the 6-h segments of a back-trajectory arriving in the parcel's class, and its rain flags.
This keeps the geographic memory of real air (most marine air has had no land contact for
10 days), which fitted Markov and semi-Markov chains miss. Rain flags become rain events; cloud
events without rain stay synthetic.

synthetic_legs draws legs from a semi-Markov chain: leg lengths log-normal around
regimes.EPISODE_H, the next class from the parcel's own sparse transition row (a Dirichlet draw
around regimes.BACK_FROM without the class itself), events as Poisson processes with
regimes.RAIN_PER_DAY and CLOUD_PER_DAY. A trajectory-based generator (real class-and-rain
sequences) has the same output.
"""
import math

from . import regimes as R


def _lu(rng, lo, hi):
    return math.exp(math.log(lo) + rng.random() * (math.log(hi) - math.log(lo)))


def _un(rng, lo, hi):
    return lo + rng.random() * (hi - lo)


def synthetic_legs(rng, first, n_seg, seg_h):
    """Legs filling n_seg segments, starting in class `first`."""
    if first in R.SINGLE_LEG:
        return [dict(regime=first, seg0=0, n_seg=n_seg)]
    rows = {}
    legs = []
    seg, cls = 0, first
    while seg < n_seg:
        h = R.EPISODE_H[cls] * math.exp(R.EPISODE_SIGMA * rng.normal())
        n = max(1, int(round(h / seg_h)))
        n = min(n, n_seg - seg)
        legs.append(dict(regime=cls, seg0=seg, n_seg=n))
        seg += n
        if cls not in rows:
            names = [c for c in R.BACK_FROM[cls] if c != cls and c not in R.SINGLE_LEG]
            mean = [R.BACK_FROM[cls][c] for c in names]
            tot = sum(mean)
            w = rng.dirichlet([R.ROW_CONCENTRATION * len(names) * m / tot for m in mean])
            rows[cls] = dict(zip(names, w))
        row = rows[cls]
        cls = rng.choice(list(row), p=list(row.values()))
    return legs


def traj_legs(bank, rng, regime, n_seg, seg_h, season=None, min_episode_h=12):
    """Legs and per-segment rain flags from a real history; also the arrival metadata."""
    h = bank.draw(regime, season=season, rng=rng, hours=n_seg * seg_h, step_h=int(seg_h),
                  min_episode_h=min_episode_h)
    legs = []
    for s, c in enumerate(h["classes"]):
        if legs and legs[-1]["regime"] == c:
            legs[-1]["n_seg"] += 1
        else:
            legs.append(dict(regime=c, seg0=s, n_seg=1))
    return legs, h["wet"], h


def _events_for(rng, regime, seg_s, rain=None):
    """Events in one segment. rain: None (Poisson with RAIN_PER_DAY) or True/False (from a
    real history: one rain event or none)."""
    ev = []
    for kind, per_day in (("rain", R.RAIN_PER_DAY[regime]), ("cloud", R.CLOUD_PER_DAY[regime])):
        if kind == "rain" and rain is not None:
            k = 1 if rain else 0
        else:
            k = rng.poisson(per_day * seg_s / 86400.0)
        for _ in range(k):
            dur = _un(rng, *R.EVENT_H) * 3600.0
            t0 = rng.random() * max(seg_s - dur, 0.0)
            ss = _lu(rng, *R.SUPERSAT.get(regime, R.SUPERSAT_DEFAULT))
            e = dict(kind=kind, t0=round(t0), t1=round(min(t0 + dur, seg_s)), supersat=ss,
                     rate_aq=-math.log(1 - _un(rng, *R.F_AQ)) / dur,
                     rate_act=0.0, rate_int=0.0, rate_gas=0.0)
            if kind == "rain":
                e["rate_act"] = -math.log(1 - _un(rng, *R.E_ACT)) / dur
                e["rate_int"] = -math.log(1 - _un(rng, *R.E_INT)) / dur
                e["rate_gas"] = -math.log(1 - _un(rng, *R.E_GAS)) / dur
            ev.append(e)
    # events in one segment do not overlap: keep them in time order, drop overlaps
    ev.sort(key=lambda e: e["t0"])
    out = []
    for e in ev:
        if not out or e["t0"] >= out[-1]["t1"]:
            out.append(e)
    return out


def synthetic_events(rng, legs, seg_h, wet=None):
    """Events for each segment of the parcel, by the class of the leg it is in. wet: rain
    flags per segment from a real history (else rain is Poisson too)."""
    events = {}
    for leg in legs:
        for s in range(leg["seg0"], leg["seg0"] + leg["n_seg"]):
            # one rain event per wet spell (its first segment): the 6-h ERA5 accumulations
            # flag about two segments per spell
            rain = None if wet is None else bool(wet[s]) and not (s > 0 and wet[s - 1])
            ev = _events_for(rng, leg["regime"], seg_h * 3600.0, rain)
            if ev:
                events[s] = ev
    from .recipe import P
    if P["loft"]:
        # air that enters the free troposphere from a boundary-layer class has usually risen
        # through cloud with precipitation: a strong rain event in the first segment aloft
        k = P["loft"]
        for prev, leg in zip(legs, legs[1:]):
            if (leg["regime"] in k.get("into", ["free_troposphere"])
                    and prev["regime"] not in ("free_troposphere", "aged_remote")
                    and rng.random() < k["prob"]):
                dur = _un(rng, *R.EVENT_H) * 3600.0
                ss = _lu(rng, *R.SUPERSAT.get(leg["regime"], R.SUPERSAT_DEFAULT))
                e = dict(kind="rain", t0=0, t1=round(dur), supersat=ss,
                         rate_aq=-math.log(1 - _un(rng, *R.F_AQ)) / dur,
                         rate_act=-math.log(1 - _un(rng, *k["e_act"])) / dur,
                         rate_int=-math.log(1 - _un(rng, *R.E_INT)) / dur,
                         rate_gas=-math.log(1 - _un(rng, *R.E_GAS)) / dur, loft=True)
                rest = [x for x in events.get(leg["seg0"], []) if x["t0"] >= e["t1"]]
                events[leg["seg0"]] = [e] + rest
    return events
