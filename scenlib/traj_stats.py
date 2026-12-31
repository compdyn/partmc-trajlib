"""Statistics of classified back-trajectories, the compact sequence bank and the summary.

  python -m scenlib.traj_stats RUN.npz BANK.npz SUMMARY.txt [--compare RUN2.npz ...]

RUN.npz is written by scenlib.traj_run. Every statistic is weighted by the trajectory weight
(the start-point air mass; equal by construction) and given by arrival class (class at time 0)
and, where noted, by season of arrival (DJF, MAM, JJA, SON; calendar, not hemisphere-relative).
Sequences are indexed backward: index 0 is the arrival, index k is k * 3 h earlier.

BANK.npz (read by scenlib.traj_bank) holds per trajectory: arrival lat, lon, month, day of year,
hour, pressure (hPa), height above ground (m), arrival class and season; the 3-hourly class
codes and precipitation rates; the "low" flag (in the boundary layer or below 700 hPa) and the
wet flags at 0.1 and 0.5 mm/h.

--compare RUN2.npz: arrival shares, 6-h persistence and 10-day isolation of other runs (e.g.
--no-mix), for the sensitivity section.
--supplement RUN3.npz: extra trajectories (traj_run --keep) arriving in rare classes; they are
added to the bank only (flag main = False), so that a parcel of a rare class has more histories
to draw from. Within an arrival class they are drawn from the same air-mass weighted
distribution, so resampling within a class stays unbiased; class shares must use main only.
"""
import argparse
from collections import Counter

import numpy as np

from . import traj_classes as tc

C = tc.CLASSES
NC = len(C)
SEASONS = ("DJF", "MAM", "JJA", "SON")
SHORT = {"urban": "urb", "polluted_continental": "pol", "forest": "for",
         "biomass_burning": "bb", "marine": "mar", "coastal_shipping": "cst", "dust": "dst",
         "polar": "pla", "free_troposphere": "ft"}
LAND = np.array([c in tc.LAND_CLASSES for c in C])
ANTH = np.array([c in tc.ANTHRO_CLASSES for c in C])


def season_of(month):
    return ((np.asarray(month) % 12) // 3).astype(np.int8)      # 0 DJF, 1 MAM, 2 JJA, 3 SON


def wquant(x, w, qs):
    """Weighted quantiles (x may hold inf for censored values)."""
    if len(x) == 0:
        return [np.nan] * len(qs)
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    return [x[min(np.searchsorted(cw, q), len(x) - 1)] for q in qs]


def fmt_h(x):
    if np.isnan(x):
        return "   -"
    if np.isinf(x):
        return ">240"
    return "%4.0f" % x


def runs(seq):
    """Run-length encoding of a 1-D sequence: list of (value, start, length)."""
    out = []
    s = 0
    for k in range(1, len(seq) + 1):
        if k == len(seq) or seq[k] != seq[s]:
            out.append((seq[s], s, k - s))
            s = k
    return out


def first_index(mask):
    """Index of the first True along axis 1, inf if none."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1).astype(float), np.inf)


# ------------------------------------------------------------------------------------------
def arrival_shares(cls0, w, season):
    tab = np.zeros((5, NC))
    for c in range(NC):
        tab[0, c] = w[cls0 == c].sum() / w.sum()
        for s in range(4):
            m = season == s
            tab[1 + s, c] = w[m & (cls0 == c)].sum() / w[m].sum()
    return tab


def transitions(cls, w, step=2, sel=None):
    """Forward-time transition matrix over `step` 3-h intervals: P(class at t+6h | class at t)."""
    T = np.zeros((NC, NC))
    sel = np.ones(len(cls), bool) if sel is None else sel
    c, ww = cls[sel], w[sel]
    for k in range(cls.shape[1] - step):
        np.add.at(T, (c[:, k + step], c[:, k]), ww)
    return T / np.maximum(T.sum(axis=1, keepdims=True), 1e-30), T.sum(axis=1)


def episodes(cls, w, stride=1):
    """Episode lengths (h) per class: complete runs and the share of runs that are censored."""
    dt = 3 * stride
    L = {c: [] for c in range(NC)}
    W = {c: [] for c in range(NC)}
    cens = np.zeros(NC)
    tot = np.zeros(NC)
    for i in range(len(cls)):
        seq = cls[i, ::stride]
        for v, s, n in runs(seq):
            tot[v] += w[i]
            if s == 0 or s + n == len(seq):
                cens[v] += w[i]
                continue
            L[v].append(n * dt)
            W[v].append(w[i])
    return {c: (np.array(L[c], float), np.array(W[c], float)) for c in L}, cens / np.maximum(tot, 1e-30)


def never_touched(cls, w, cls0, npts):
    """share[A, B]: of trajectories arriving in A, the share never in B within npts points."""
    vis = np.zeros((len(cls), NC), bool)
    for c in range(NC):
        vis[:, c] = (cls[:, :npts] == c).any(axis=1)
    out = np.full((NC, NC), np.nan)
    for a in range(NC):
        m = cls0 == a
        if w[m].sum() > 0:
            out[a] = (w[m][:, None] * ~vis[m]).sum(axis=0) / w[m].sum()
    return out, vis


def common_sets(vis, w, cls0, top=5):
    res = {}
    for a in range(NC):
        m = np.where(cls0 == a)[0]
        cnt = Counter()
        for i in m:
            cnt[tuple(np.where(vis[i])[0])] += w[i]
        tot = w[m].sum()
        res[a] = [(k, v / tot) for k, v in cnt.most_common(top)] if tot > 0 else []
    return res


# ------------------------------------------------------------------------------------------
def semi_markov_check(cls, w, cls0, rng, nsim=20000, stride=2):
    """Compare the data with chains fitted to them (6-hourly, run backward in time from the
    arrival class, which is drawn with the data's shares):
      markov       one transition matrix P(class at t-6h | class at t)
      markov_arr   one such matrix per arrival class (a mixture of chains)
      semi_markov  jump chain between episodes and episode lengths per class (Kaplan-Meier,
                   so episodes cut by the end of the 10 days count as censored); the first
                   episode's length is drawn from the data's first episodes of that class
    Returns, per model, the simulated arrival classes and the classes visited in 10 days."""
    seqs = cls[:, ::stride]
    n = seqs.shape[1]
    M = np.zeros((NC, NC))
    Ma = np.zeros((NC, NC, NC))
    for k in range(n - 1):
        np.add.at(M, (seqs[:, k], seqs[:, k + 1]), w)
        np.add.at(Ma, (cls0, seqs[:, k], seqs[:, k + 1]), w)
    norm = lambda X: X / np.maximum(X.sum(axis=-1, keepdims=True), 1e-30)
    M, Ma = norm(M), norm(Ma)
    for a in range(NC):                       # rows never seen for this arrival class
        for c in range(NC):
            if Ma[a, c].sum() == 0:
                Ma[a, c] = M[c]
    first = {c: [] for c in range(NC)}
    dur = {c: [] for c in range(NC)}
    Q = np.zeros((NC, NC))
    for i in range(len(seqs)):
        r = runs(seqs[i])
        first[r[0][0]].append(r[0][2])
        for j, (v, s, L) in enumerate(r):
            if j + 1 < len(r):
                Q[v, r[j + 1][0]] += w[i]
            if s > 0:
                dur[v].append((L, s + L < n))       # (length, complete)
    Q = norm(Q)
    km = {}
    for c in range(NC):                       # Kaplan-Meier: lengths and cumulative P(L <= t)
        if not dur[c]:
            continue
        x = np.array(dur[c])
        ts = np.unique(x[x[:, 1] == 1, 0])
        S, cdf = 1.0, []
        for t in ts:
            at_risk = (x[:, 0] >= t).sum()
            S *= 1 - ((x[:, 0] == t) & (x[:, 1] == 1)).sum() / at_risk
            cdf.append(1 - S)
        km[c] = (ts, np.array(cdf))
    p0 = np.bincount(cls0, w, NC) / w.sum()
    cum = lambda P: np.cumsum(P, axis=-1)
    CM, CMa, CQ = cum(M), cum(Ma), cum(Q)
    pick = lambda cp: min(int(np.searchsorted(cp, rng.random() * cp[-1])), NC - 1)
    out = {}
    for name in ("markov", "markov_arr", "semi_markov"):
        vis = np.zeros((nsim, NC), bool)
        a0 = rng.choice(NC, nsim, p=p0)
        for i in range(nsim):
            c = a0[i]
            k = 0
            first_ep = True
            while k < n:
                vis[i, c] = True
                if name == "markov":
                    k += 1
                    c = pick(CM[c])
                    continue
                if name == "markov_arr":
                    k += 1
                    c = pick(CMa[a0[i], c])
                    continue
                if first_ep:
                    L = first[c][rng.integers(len(first[c]))]
                    first_ep = False
                elif c in km:
                    ts, cdf = km[c]
                    j = np.searchsorted(cdf, rng.random())
                    L = ts[j] if j < len(ts) else n            # beyond the longest: lasts
                else:
                    L = n
                k += L
                if Q[c].sum() == 0:
                    break
                c = pick(CQ[c])
        out[name] = (a0, vis)
    return out, M, Q


# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("bank")
    ap.add_argument("summary")
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--supplement", default=None)
    ap.add_argument("--stats", default=None, help="npz with the full tables (default: "
                    "SUMMARY with .npz)")
    a = ap.parse_args()
    d = np.load(a.run)
    cls = d["cls"].astype(np.int64)
    w = d["weight"].astype(float)
    N, npt = cls.shape
    cls0 = cls[:, 0]
    season = season_of(d["arr_month"])
    low = d["in_bl"] | (d["p"] >= tc.WET_P_MIN)
    wets = {thr: tc.wet_flags(d["p"], d["in_bl"], d["precip"], thr) for thr in tc.WET_THRESHOLDS}

    # bank
    bank = dict(cls=cls.astype(np.uint8), precip=d["precip"].astype(np.float16), low=low,
                wet01=wets[0.1], wet05=wets[0.5], arr_lat=d["lat"][:, 0], arr_lon=d["lon"][:, 0],
                arr_month=d["arr_month"], arr_doy=d["arr_doy"], arr_hour=d["arr_hour"],
                arr_p_hpa=(d["p"][:, 0] / 100).astype(np.float32), arr_zagl=d["zagl"][:, 0],
                arr_class=cls0.astype(np.uint8), arr_season=season, weight=w.astype(np.float32),
                main=np.ones(N, bool))
    nsup = 0
    if a.supplement:
        e = np.load(a.supplement)
        lo = e["in_bl"] | (e["p"] >= tc.WET_P_MIN)
        sup = dict(cls=e["cls"].astype(np.uint8), precip=e["precip"].astype(np.float16), low=lo,
                   wet01=tc.wet_flags(e["p"], e["in_bl"], e["precip"], 0.1),
                   wet05=tc.wet_flags(e["p"], e["in_bl"], e["precip"], 0.5),
                   arr_lat=e["lat"][:, 0], arr_lon=e["lon"][:, 0], arr_month=e["arr_month"],
                   arr_doy=e["arr_doy"], arr_hour=e["arr_hour"],
                   arr_p_hpa=(e["p"][:, 0] / 100).astype(np.float32), arr_zagl=e["zagl"][:, 0],
                   arr_class=e["cls"][:, 0].astype(np.uint8), arr_season=season_of(e["arr_month"]),
                   weight=e["weight"].astype(np.float32), main=np.zeros(len(e["cls"]), bool))
        nsup = len(e["cls"])
        bank = {k: np.concatenate([bank[k], sup[k]]) for k in bank}
    np.savez_compressed(a.bank, classes=np.array(C), out_h=3, mixed=d["mixed"], **bank)
    bank_counts = np.bincount(bank["arr_class"], minlength=NC)

    L = []
    pr = lambda *x: L.append(" ".join(str(y) for y in x))
    hdr = "%-22s" % "" + " ".join("%6s" % SHORT[c] for c in C)
    pr("Back-trajectory statistics: %d trajectories of 10 days, 3-hourly points; arrival "
       "mass-weighted in the lowest 3 km; BL mixing %s; %.2f%% touched the 300 hPa lid" %
       (N, "on" if d["mixed"] else "off", 100 * np.mean(d["top_hits"] > 0)))
    pr("Class codes:", ", ".join("%d %s (%s)" % (i, c, SHORT[c]) for i, c in enumerate(C)))
    pr()

    # 1 arrival shares
    tab = arrival_shares(cls0, w, season)
    tab_i = arrival_shares(d["cls_inst"][:, 0].astype(np.int64), w, season)
    pr("== 1. Air-mass share of each class at arrival (regime weights)")
    pr(hdr)
    for r, name in enumerate(("all",) + SEASONS):
        pr("%-22s" % name + " ".join("%6.3f" % x for x in tab[r]))
    bl = tab[0].copy()
    bl[tc.CODE["free_troposphere"]] = 0
    pr("%-22s" % "BL air only" + " ".join("%6.3f" % x for x in bl / bl.sum()))
    pr("%-22s" % "all, instantaneous BLH" + " ".join("%6.3f" % x for x in tab_i[0]))
    cmp = []
    for f in a.compare:
        e = np.load(f)
        t2 = arrival_shares(e["cls"][:, 0].astype(np.int64), e["weight"].astype(float),
                            season_of(e["arr_month"]))
        pr("%-22s" % ("all, mix=%s" % bool(e["mixed"])) + " ".join("%6.3f" % x for x in t2[0]))
        cmp.append(e)
    pr("%-22s" % "bank histories" + " ".join("%6d" % x for x in bank_counts) +
       "   (%d main + %d supplement)" % (N, nsup))
    pr()

    # 2 transition matrix
    T6, occ = transitions(cls, w)
    pr("== 2. 6-hourly transition matrix P(class at t+6h | class at t), all points, all seasons")
    pr("   (rows: from; last column: share of all points in the class)")
    pr(hdr + "   share")
    for i in range(NC):
        pr("%-22s" % C[i] + " ".join("%6.3f" % x for x in T6[i]) + "  %6.3f" % (occ[i] / occ.sum()))
    Ts = {}
    for s in range(4):
        Ts[SEASONS[s]], _ = transitions(cls, w, sel=season == s)
    pr("   diagonal (persistence over 6 h) by season:")
    for s in SEASONS:
        pr("%-22s" % s + " ".join("%6.3f" % Ts[s][i, i] for i in range(NC)))
    pr()

    # 3 episode lengths
    ep3, cens3 = episodes(cls, w, 1)
    ep6, cens6 = episodes(cls, w, 2)
    pr("== 3. Episode length (h) per class: complete episodes inside the 10 days")
    pr("   3-hourly sequences (6-hourly subsample in the last three columns)")
    pr("%-22s %7s %5s %5s %5s %5s %6s | %5s %5s %5s" % ("", "n", "p10", "med", "p90", "mean",
                                                       "cens", "p10", "med", "p90"))
    for c in range(NC):
        x, ww = ep3[c]
        x6, w6 = ep6[c]
        q = wquant(x, ww, (0.1, 0.5, 0.9))
        q6 = wquant(x6, w6, (0.1, 0.5, 0.9))
        pr("%-22s %7d %5s %5s %5s %5.0f %6.2f | %5s %5s %5s" % (
            C[c], len(x), *[fmt_h(v) for v in q], np.average(x, weights=ww) if len(x) else np.nan,
            cens3[c], *[fmt_h(v) for v in q6]))
    pr("   cens: share of all episodes of the class cut by the start or end of the 10 days")
    pr()

    # 4 rain
    pr("== 4. Rain: wet = (in BL or p >= %d hPa) and ERA5 precipitation > threshold"
       % (tc.WET_P_MIN / 100))
    rain_tabs = {}
    for thr, wet in wets.items():
        tl = first_index(wet) * 3
        pr("-- threshold %.1f mm/h" % thr)
        pr("%-22s %5s | %5s %5s %5s %6s | %5s %5s %5s %6s | %6s %6s %6s" % (
            "arrival class", "share", "p10", "med", "p90", ">240h", "p10", "med", "p90", "n",
            "wetfr", "ev/day", "evlen"))
        pr("%-22s %5s | %-24s | %-24s | %s" % ("", "", "  time since last rain (h)",
                                               "  interval between events", " local, while in class"))
        # events in forward time: an event starts at its oldest point (largest index)
        tw = np.array([((cls == c) * w[:, None]).sum() for c in range(NC)])
        wtw = np.array([(((cls == c) & wet) * w[:, None]).sum() for c in range(NC)])
        starts = np.zeros(NC)
        lens = {c: [] for c in range(NC)}
        fstart = []
        for i in range(N):
            fs = []
            for v, s, n in runs(wet[i]):
                if not v:
                    continue
                if s + n < npt:                        # start seen inside the window
                    starts[cls[i, s + n - 1]] += w[i]
                    fs.append(s + n - 1)
                    if s > 0:
                        lens[cls[i, s + n - 1]].append(n * 3)
            fstart.append(fs)
        rows = []
        for c in range(NC):
            m = cls0 == c
            q = wquant(tl[m], w[m], (0.1, 0.5, 0.9))
            iv, iw = [], []
            for i in np.where(m)[0]:
                for j in range(len(fstart[i]) - 1):
                    iv.append((fstart[i][j + 1] - fstart[i][j]) * 3)
                    iw.append(w[i])
            qi = wquant(np.array(iv, float), np.array(iw, float), (0.1, 0.5, 0.9))
            wfr = wtw[c] / max(tw[c], 1e-30)
            rate = starts[c] / max(tw[c] * 3 / 24.0, 1e-30)
            cen = np.average(np.isinf(tl[m]), weights=w[m]) if m.any() else np.nan
            rows.append((tab[0, c], q, cen, qi, len(iv), wfr, rate,
                         np.mean(lens[c]) if lens[c] else np.nan))
            pr("%-22s %5.3f | %5s %5s %5s %6.2f | %5s %5s %5s %6d | %6.3f %6.3f %6.1f" % (
                C[c], tab[0, c], *[fmt_h(v) for v in q], cen, *[fmt_h(v) for v in qi],
                len(iv), wfr, rate, rows[-1][7]))
        tm = wquant(tl, w, (0.1, 0.5, 0.9))
        pr("%-22s %5s | %5s %5s %5s %6.2f |" % ("all", "1.000", *[fmt_h(v) for v in tm],
                                                np.average(np.isinf(tl), weights=w)))
        rain_tabs[thr] = rows
    pr("   time since last rain: from arrival back to the latest wet point (0 = raining now);")
    pr("   interval: between the starts of successive wet events (both starts inside the 10 days);")
    pr("   wetfr: share of 3-h points of the class that are wet; ev/day: wet-event starts per day")
    pr("   spent in the class (class at the event start);")
    pr("   evlen: mean length (h) of events seen whole.")
    pr()

    # 5 never touched and common sets
    nt_tabs = {}
    for days in (4, 10):
        npts = days * 8 + 1
        nt, vis = never_touched(cls, w, cls0, npts)
        nt_tabs[days] = nt
        pr("== 5.%s Share of trajectories (rows: arrival class) that never touch each class in "
           "the %d days before arrival" % ("a" if days == 4 else "b", days))
        pr(hdr + "  land  anthr")
        for i in range(NC):
            m = cls0 == i
            noland = np.average(~vis[m][:, LAND].any(axis=1), weights=w[m]) if m.any() else np.nan
            noanth = np.average(~vis[m][:, ANTH].any(axis=1), weights=w[m]) if m.any() else np.nan
            pr("%-22s" % C[i] + " ".join("%6.3f" % x for x in nt[i]) + " %6.3f %6.3f" %
               (noland, noanth))
        pr("   land: never any land class (urban, pol, forest, bb, dust); anthr: never urban or pol")
        pr("-- most common sets of classes visited in %d days, by arrival class (share)" % days)
        cs = common_sets(vis, w, cls0)
        for i in range(NC):
            pr("%-22s" % C[i] + "; ".join("{%s} %.2f" % (",".join(SHORT[C[k]] for k in s), v)
                                          for s, v in cs[i]))
        nd = vis.sum(axis=1)
        pr("   mean number of distinct classes visited: " + ", ".join(
            "%s %.2f" % (SHORT[C[i]], np.average(nd[cls0 == i], weights=w[cls0 == i]))
            for i in range(NC) if (cls0 == i).any()))
        pr()

    # 6 contact times
    pr("== 6. Time (h) since last contact, by arrival class (p10, median, p90; share > 240 h)")
    pr("%-22s | %5s %5s %5s %6s | %5s %5s %5s %6s" % ("", "p10", "med", "p90", ">240h", "p10",
                                                     "med", "p90", ">240h"))
    pr("%-22s | %-25s | %-25s" % ("", "  any land class", "  urban or pol. continental"))
    tland = first_index(LAND[cls]) * 3
    tanth = first_index(ANTH[cls]) * 3
    for i in range(NC):
        m = cls0 == i
        if not m.any():
            continue
        q1 = wquant(tland[m], w[m], (0.1, 0.5, 0.9))
        q2 = wquant(tanth[m], w[m], (0.1, 0.5, 0.9))
        pr("%-22s | %5s %5s %5s %6.2f | %5s %5s %5s %6.2f" % (
            C[i], *[fmt_h(v) for v in q1], np.average(np.isinf(tland[m]), weights=w[m]),
            *[fmt_h(v) for v in q2], np.average(np.isinf(tanth[m]), weights=w[m])))
    pr()

    # 6b sensitivity to BL mixing
    if cmp:
        pr("== 6b. Sensitivity to the boundary-layer treatment: 6-h persistence P(i -> i), share")
        pr("   of arrivals with no land contact in 10 days, mean number of classes visited")
        runs_ = [("mixed (main)", cls, w)] + [("mix=%s" % bool(e["mixed"]),
                                               e["cls"].astype(np.int64),
                                               e["weight"].astype(float)) for e in cmp]
        for name, cc, ww in runs_:
            Tm, _ = transitions(cc, ww)
            _, vv = never_touched(cc, ww, cc[:, 0], npt)
            nl = [np.average(~vv[cc[:, 0] == i][:, LAND].any(1), weights=ww[cc[:, 0] == i])
                  if (cc[:, 0] == i).any() else np.nan for i in range(NC)]
            ncl = [np.average(vv[cc[:, 0] == i].sum(1), weights=ww[cc[:, 0] == i])
                   if (cc[:, 0] == i).any() else np.nan for i in range(NC)]
            pr("%-22s" % (name + " P(i->i)") + " ".join("%6.3f" % Tm[i, i] for i in range(NC)))
            pr("%-22s" % (name + " noland") + " ".join("%6.3f" % x for x in nl))
            pr("%-22s" % (name + " ncls") + " ".join("%6.2f" % x for x in ncl))
        pr()

    # 7 Markov / semi-Markov check
    rng = np.random.default_rng(7)
    sim, M, Q = semi_markov_check(cls, w, cls0, rng)
    _, vis10 = never_touched(cls, w, cls0, npt)
    pr("== 7. Can a chain reproduce the 10-day structure? Share of trajectories arriving in each")
    pr("   class that never touch any land class / any anthropogenic class in 10 days, and the")
    pr("   mean number of distinct classes visited: data vs. chains fitted to these data: a Markov")
    pr("   chain, Markov chains per arrival class (a mixture), and a semi-Markov chain")
    pr("%-22s %-20s %-20s %-20s %-20s" % ("", "    data", "    Markov", "  Markov by arrival",
                                          "    semi-Markov"))
    pr("%-22s %-20s %-20s %-20s %-20s" % ("", *["noland noanth ncls"] * 4))
    for i in range(NC):
        m = cls0 == i
        if not m.any():
            continue
        cells = ["%6.3f %6.3f %5.2f" % (np.average(~vis10[m][:, LAND].any(1), weights=w[m]),
                                        np.average(~vis10[m][:, ANTH].any(1), weights=w[m]),
                                        np.average(vis10[m].sum(1), weights=w[m]))]
        for name in ("markov", "markov_arr", "semi_markov"):
            a0, v = sim[name]
            mm = a0 == i
            cells.append("%6.3f %6.3f %5.2f" % ((~v[mm][:, LAND].any(1)).mean(),
                                                (~v[mm][:, ANTH].any(1)).mean(),
                                                v[mm].sum(1).mean()))
        pr("%-22s %-20s %-20s %-20s %-20s" % (C[i], *cells))
    pr()
    pr("Embedded jump chain (forward time): P(next episode class | current), 6-hourly episodes")
    pr(hdr)
    Qf = np.zeros((NC, NC))
    seqs = cls[:, ::2]
    for i in range(N):
        r = runs(seqs[i])
        for j in range(len(r) - 1):
            Qf[r[j + 1][0], r[j][0]] += w[i]          # backward order: r[j+1] is earlier
    Qf /= np.maximum(Qf.sum(axis=1, keepdims=True), 1e-30)
    for i in range(NC):
        pr("%-22s" % C[i] + " ".join("%6.3f" % x for x in Qf[i]))
    pr()

    txt = "\n".join(L) + "\n"
    open(a.summary, "w").write(txt)
    print(txt)
    stats = a.stats or a.summary.rsplit(".", 1)[0] + ".npz"
    np.savez_compressed(stats, classes=np.array(C), seasons=np.array(SEASONS),
                        arrival_shares=tab, arrival_shares_inst_blh=tab_i, trans6=T6,
                        trans6_season=np.array([Ts[s] for s in SEASONS]),
                        trans6_by_arrival=np.array([transitions(cls, w, sel=cls0 == c)[0]
                                                    for c in range(NC)]),
                        jump_chain=Qf, never_4d=nt_tabs[4], never_10d=nt_tabs[10],
                        ep_len_q=np.array([wquant(*ep6[c], (0.1, 0.25, 0.5, 0.75, 0.9))
                                           for c in range(NC)]))


if __name__ == "__main__":
    main()
