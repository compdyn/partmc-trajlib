"""Asynchronous staggered pool of parcels on one node.

Each of n_lanes lanes runs one parcel at a time, segment by segment, as a serial PartMC process.
When a parcel reaches the end of its life the lane starts a new parcel. Lanes never wait for each
other: there is no barrier.

The pool is the list of all finished segment states of this ensemble. It is used in two ways:
  - background: for each segment a parcel takes a recent pool state of another parcel (its
    "partner") as the aerosol and gas it dilutes with;
  - initial state: a new parcel starts from a recent pool state (before the pool has enough
    states it starts from a lognormal seed population instead).
With --mixing legs (default) a parcel is a sequence of legs (history.py): in each leg it is in
one environment class, with that class's emissions and meteorology, and mixes with ONE pool
state of that class, chosen at the start of the leg and kept for the whole leg (falling back to
a BACK_FROM class if the pool has no state of the leg's class yet). Rain and cloud events are
scheduled per segment and run by PartMC's scavenging process. Classes change only between legs,
along each parcel's own sparse transition row, so exposure is time-correlated and parcels differ
in kind (some never meet some classes). The partner is scaled to the leg's back_n100 as below.
With --mixing pathways the partner's regime is drawn from regimes.BACK_FROM (or
INIT_FROM), which follows physical exchange pathways, and the partner is scaled down so that its
number above 100 nm is a value drawn from the receiving regime's back_n100 range: the partner
gives the composition and mixing state, the receiving regime the amount. With --mixing uniform
the partner is from the same regime with probability --same-regime and from
any regime otherwise, scaled by the parcel's back_scale or init_scale.
So populations are reused across parcels and grow older and more processed over generations,
while all lanes run in parallel. Lifetimes are drawn at random, so births are staggered.

With --gas-model partner a parcel dilutes with the gases of its partner and starts
from the gases of its initial state. Nothing then removes the long-lived gases, and they
accumulate over the generations. With --gas-model drawn (the library) each parcel draws a gas background
(partmc_io.gas_background), takes only a share of the partner's excess over the partner's own
background, and loses gases by dry deposition after each segment (partmc_io.apply_gas_loss).

Each state carries a depth: 0 for seeds, and otherwise one more than the largest depth among the
states it was built from (its initial state and all its backgrounds). The library keeps states
of depth >= 2, which no longer remember the lognormal seeds directly.

Everything a segment used is logged (log.jsonl), so any parcel can be replayed later with other
options (time step, random seed, mixing state of the emissions); see replay.py.

Run: python -m scenlib.ensemble --root DIR --ens K --lanes 128 --exe PATH/partmc [options]
"""
import argparse
import json
import os
import random
import subprocess
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

from . import partmc_io as io
from . import quota, recipe
from .regimes import BACK_FROM, INIT_FROM, ScenarioSampler


def rand_init_for(*keys):
    return zlib.crc32(("/".join(str(k) for k in keys)).encode()) % 2147483646 + 1


def run_partmc(exe, sdir, timeout):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    t0 = time.time()
    with open(os.path.join(sdir, "partmc.log"), "w") as log:
        try:
            rc = subprocess.run([exe, "run.spec"], cwd=sdir, stdout=log,
                                stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -999
    return rc, time.time() - t0


class Ensemble:
    def __init__(self, args):
        self.a = args
        self.stop = False
        self.dir = os.path.join(args.root, f"ens{args.ens:03d}")
        self.watch = quota.Watch(args.root, on_stop=self.stop_for_quota)
        os.makedirs(self.dir, exist_ok=True)
        self.opts = dict(n_part=args.n_part, del_t=args.del_t, seg_h=args.seg_h,
                         t_output=args.t_output, mosaic=not args.no_mosaic,
                         nucleation=not args.no_nucleation)
        self.sampler = ScenarioSampler(seed=1000 + args.ens,
                                       regimes=args.regimes.split(",") if args.regimes else None,
                                       class_weights=args.class_weights)
        self.rng = random.Random(args.ens)
        self.bank = None
        if args.mixing == "legs" and args.history == "traj":
            from .traj_bank import Bank
            self.bank = Bank(args.bank) if args.bank else Bank()
        self.lock = threading.Lock()
        self.pool = []            # dicts: file, gas, pid, seg, regime, depth, t_done
        self.n_parcels = 0
        self.parcel_h = 0.0
        self.t_start = time.time()
        self.log = open(os.path.join(self.dir, "log.jsonl"), "a")
        with open(os.path.join(self.dir, "options.json"), "w") as f:
            json.dump(dict(vars(args), opts=self.opts, recipe_settings=recipe.P), f, indent=1)

    def stop_for_quota(self, reason):
        """Start no new segment; the running ones finish."""
        self.stop = True
        with open(os.path.join(self.dir, "stopped.txt"), "w") as f:
            f.write(reason + "\n")

    # --- pool -----------------------------------------------------------------------------
    def recent_pool(self, exclude_pid=None):
        """Recent pool states (the last pool_window per lane), excluding a parcel's own."""
        with self.lock:
            recent = self.pool[-self.a.pool_window * self.a.lanes:]
        return [p for p in recent if p["pid"] != exclude_pid]

    def pick(self, exclude_pid, regime, table):
        """A partner pool state for a parcel of the given regime, or None."""
        cands = self.recent_pool(exclude_pid)
        if not cands:
            return None
        if self.a.mixing == "uniform":
            if self.rng.random() < self.a.same_regime:
                same = [p for p in cands if p["regime"] == regime]
                if same:
                    cands = same
            return self.rng.choice(cands)
        by = {}
        for p in cands:
            by.setdefault(p["regime"], []).append(p)
        w = {r: x for r, x in table[regime].items() if r in by}
        if not w:
            return None
        r = self.rng.choices(list(w), weights=list(w.values()))[0]
        return self.rng.choice(by[r])

    def scale_for(self, sc, partner, fixed):
        """Scale of a partner state used as background or initial state."""
        if self.a.mixing == "uniform":
            return fixed
        lo, hi = sc["back_n100"]
        target = lo * (hi / lo) ** self.rng.random()
        return min(1.0, target / max(partner["n100"], 1.0))

    # --- one parcel -----------------------------------------------------------------------
    def new_parcel(self):
        with self.lock:
            pid = self.n_parcels
            self.n_parcels += 1
            if self.a.mixing == "legs":
                sc = self.sampler.sample_parcel(self.a.seg_h, events=not self.a.no_events,
                                                bank=self.bank)
            else:
                sc = self.sampler.sample(self.a.seg_h)
        sc["w_airmass"] = self.sampler.airmass_weight(sc["regime"])
        if self.a.gas_model == "drawn":
            g = random.Random(f"gas-{self.a.ens}-{pid}")
            sc["gas_level"] = g.random()            # level of the gas background, 0 to 1
            sc["dep_factor"] = 0.5 * 4.0 ** g.random()   # factor on the deposition velocities
            if recipe.P["gas_split"]:
                sc["gas_levels"] = {k: g.random() for k in io.GAS_GROUPS}
        pdir = os.path.join(self.dir, f"p{pid:05d}")
        io.write_parcel_files(pdir, sc)
        with open(os.path.join(pdir, "scenario.json"), "w") as f:
            json.dump(sc, f, indent=1)
        return pid, pdir, sc

    def gases(self, leg, sc, other=None, share=0.0):
        """Background or initial gases of a parcel in a leg, given the pool state it mixes
        with or starts from (None: a seed population) and the scale of that state."""
        if self.a.gas_model == "partner":
            return other["gas"] if other is not None else io.regime_gas_background(leg)
        back = io.gas_background(leg, sc)
        if other is None:
            return back
        return io.mix_gas(back, other["gas"], share, other["gas_bg"])

    def run_parcel(self, lane):
        pid, pdir, sc = self.new_parcel()
        depth = 0
        restart = None
        P = recipe.P
        partner, partner_leg, aloft, cross = None, None, False, False
        for seg in range(sc["n_seg"]):
            if self.stop:
                return
            sdir = os.path.join(pdir, f"s{seg:02d}")
            leg = io.leg_for_seg(sc, seg)
            rec = dict(ens=self.a.ens, pid=pid, seg=seg, lane=lane, regime=leg["regime"],
                       parcel_regime=sc["regime"], w_airmass=sc.get("w_airmass"))
            if "legs" in sc:
                rec["leg"] = sc["legs"].index(leg)
                rec["n_events"] = len(sc.get("events", {}).get(str(seg), []))
            # background: a partner's state, or the seed population. With legs the partner is
            # chosen at the start of each leg and kept; otherwise a new one every segment.
            # With a recipe the leg may instead take air from aloft (a drawn seed population)
            # or a pool state of another class (entrainment, transport), also kept for the leg.
            keep = (self.a.mixing == "legs" and partner_leg is leg
                    and (aloft or (partner is not None
                                   and (cross or partner["regime"] == leg["regime"]))))
            if not keep:
                aloft = self.rng.random() < P["aloft_back"].get(leg["regime"], 0.0)
                cross, u, other = False, self.rng.random(), None
                for cls, pr in P["cross"].get(leg["regime"], {}).items():
                    if u < pr:
                        other = cls
                        break
                    u -= pr
                if self.a.mixing == "legs":
                    partner = self.pick(pid, leg["regime"],
                                        {leg["regime"]: {leg["regime"]: 1.0}})
                    if partner is None:
                        partner = self.pick(pid, leg["regime"], BACK_FROM)
                else:
                    partner = self.pick(pid, leg["regime"], BACK_FROM)
                if other is not None:
                    q = self.pick(pid, leg["regime"], {leg["regime"]: {other: 1.0}})
                    if q is not None:
                        partner, cross = q, True
                if aloft:
                    partner = None
                partner_leg = leg
                back_scale = (self.scale_for(leg, partner, leg["back_scale"])
                              if partner is not None else leg["back_scale"])
            if partner is None:
                seed = io.aloft_seed(leg) if aloft else leg["seed"]
                back_writer = lambda path, sd=seed: io.write_seed_dist(path, sd, back_scale)
                back_gas = self.gases(leg, sc)
                rec["back"] = "aloft" if aloft else None
                rec["back_scale"] = back_scale
            else:
                back_writer = lambda path, f=partner["file"], s=back_scale: \
                    io.write_population_dist(path, f, s)
                back_gas = self.gases(leg, sc, partner, io.GAS_SHARE * back_scale)
                rec["back"] = partner["file"]
                rec["back_regime"] = partner["regime"]
                rec["back_scale"] = back_scale
                depth = max(depth, partner["depth"] + 1)
            init_writer, init_gas = None, None
            if seg == 0:
                src = None
                init_aloft = self.rng.random() < P["aloft_init"].get(leg["regime"], 0.0)
                if len(self.recent_pool()) >= self.a.min_pool and not init_aloft:
                    src = self.pick(pid, sc["regime"], INIT_FROM)
                if src is None:
                    seed = io.aloft_seed(leg) if init_aloft else leg["seed"]
                    init_writer = lambda path, sd=seed: io.write_seed_dist(path, sd)
                    init_gas = self.gases(leg, sc)
                    rec["init"] = "aloft" if init_aloft else None
                    rec["init_scale"] = 1.0
                else:
                    scale = self.scale_for(leg, src, leg["init_scale"])
                    init_writer = lambda path, f=src["file"], s=scale: io.write_population_dist(
                        path, f, s)
                    init_gas = self.gases(leg, sc, src, scale)
                    rec["init"] = src["file"]
                    rec["init_regime"] = src["regime"]
                    rec["init_scale"] = scale
                    depth = max(depth, src["depth"] + 1)
            rec["restart"] = restart
            rec["rand_init"] = rand_init_for(self.a.ens, pid, seg)
            io.write_segment(sdir, sc, seg, self.opts, restart_file=restart,
                             init_dist_writer=init_writer, init_gas=init_gas,
                             back_dist_writer=back_writer, back_gas=back_gas,
                             rand_init=rec["rand_init"])
            rc, wall = run_partmc(self.a.exe, sdir, self.a.seg_timeout)
            final = io.last_output(sdir) if rc == 0 else None
            if final is not None and not io.check_output(final):
                rc, final = 97, None    # finished, but the state is broken (NaN or RH)
            if final is not None and self.a.gas_model == "drawn":
                io.apply_gas_loss(sdir, sc, seg, self.opts)
            rec.update(rc=rc, wall=round(wall, 2), final=final, depth=depth,
                       t_done=round(time.time() - self.t_start, 1))
            with self.lock:
                self.log.write(json.dumps(rec) + "\n")
                self.log.flush()
            if final is None:
                return
            if not self.a.no_pack:
                io.pack_segment(sdir)
                final = io.last_output(sdir)
            gas = io.read_gas(final)
            n100 = io.read_n100(final)
            with self.lock:
                gas_bg = io.gas_background(leg, sc) if self.a.gas_model == "drawn" else None
                self.pool.append(dict(file=os.path.abspath(final), gas=gas, n100=n100,
                                      gas_bg=gas_bg,
                                      pid=pid, seg=seg,
                                      regime=leg["regime"], depth=depth,
                                      t_done=time.time() - self.t_start))
                self.parcel_h += self.a.seg_h
                if self.parcel_h >= self.a.budget_h:
                    self.stop = True
            restart = os.path.abspath(final)
            if time.time() - self.t_start + 1.5 * wall > self.a.wall_limit:
                # the next segment of this parcel would likely not fit: retire this lane only
                return "lane_done"

    def lane_loop(self, lane):
        # stagger the start a little so that lanes do not all write at once
        time.sleep(lane * 0.05)
        while not self.stop:
            try:
                if self.run_parcel(lane) == "lane_done":
                    return
            except Exception as e:   # keep the lane alive, but record the error
                with self.lock:
                    self.log.write(json.dumps(dict(lane=lane, error=repr(e))) + "\n")
                    self.log.flush()
                time.sleep(1)

    def run(self):
        with ThreadPoolExecutor(max_workers=self.a.lanes) as ex:
            list(ex.map(self.lane_loop, range(self.a.lanes)))
        self.log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--ens", type=int, default=0)
    p.add_argument("--lanes", type=int, default=128)
    p.add_argument("--exe", required=True)
    p.add_argument("--n-part", type=int, default=10000)
    p.add_argument("--del-t", type=float, default=300)
    p.add_argument("--seg-h", type=float, default=6)
    p.add_argument("--t-output", type=float, default=10800,
                   help="output interval (s), unless the regime sets its own")
    p.add_argument("--budget-h", type=float, default=1e9, help="total parcel-hours")
    p.add_argument("--wall-limit", type=float, default=3600, help="seconds")
    p.add_argument("--seg-timeout", type=float, default=3600)
    p.add_argument("--pool-window", type=int, default=2,
                   help="recent states per lane that partners are drawn from")
    p.add_argument("--min-pool", type=int, default=32,
                   help="pool states needed before births start from the pool")
    p.add_argument("--mixing", choices=("legs", "pathways", "uniform"), default="legs",
                   help="how partners are chosen and scaled (see the module doc)")
    p.add_argument("--same-regime", type=float, default=0.5,
                   help="--mixing uniform: probability of a partner from the same regime")
    p.add_argument("--regimes", default="")
    p.add_argument("--no-mosaic", action="store_true")
    p.add_argument("--no-nucleation", action="store_true")
    p.add_argument("--history", choices=("traj", "synthetic"), default="traj",
                   help="--mixing legs: real ERA5 histories (traj_bank) or the synthetic chain")
    p.add_argument("--bank", default="", help="trajectory bank file (default: traj_bank's)")
    p.add_argument("--class-weights", choices=("equal", "airmass_sqrt"), default="equal",
                   help="birth probabilities of the arrival classes (see regimes.py)")
    p.add_argument("--recipe", choices=sorted(recipe.RECIPES), default="library",
                   help="settings of the scenarios (recipe.py)")
    p.add_argument("--recipe-file", default="",
                   help="JSON file with settings that override the recipe's (tests)")
    p.add_argument("--gas-model", choices=("partner", "drawn"), default=None,
                   help="partner: the gases of the partner state; drawn: a drawn "
                        "background, a share of the partner's excess, and dry deposition "
                        "(default: the recipe's)")
    p.add_argument("--no-pack", action="store_true",
                   help="keep each segment's input files and t=0 output as they are")
    p.add_argument("--no-events", action="store_true",
                   help="no rain or cloud events (needs no do_scavenging in PartMC)")
    args = p.parse_args()
    recipe.use(args.recipe, args.recipe_file or None)
    args.gas_model = args.gas_model or recipe.P["gas_model"]
    Ensemble(args).run()


if __name__ == "__main__":
    main()
