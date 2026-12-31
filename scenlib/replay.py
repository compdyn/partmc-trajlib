"""Replay parcels of an ensemble with the same inputs and changed options.

  python -m scenlib.replay --ens-dir RUNS/ens000 --out RUNS/replay_X --variant NAME
         --exe PATH/partmc [--pids 0,5,9 | --n-parcels 64] [--del-t 300] [--seed-offset 1]
         [--alpha0 VALUE | --alpha0-factor F] [--frac 0.2] [--emitting] [--jobs 128]
  python -m scenlib.replay --ens-dir RUNS/ens000 --out RUNS/replay_X --variant NAME --rebuild

Each parcel's records are appended to replay.jsonl as soon as the parcel finishes, so a run
stopped by its time limit keeps what it finished. --rebuild writes replay.jsonl again from the
outputs on disk: a replayed segment counts as finished when it has as many output files as the
original segment.

A replayed parcel uses the same scenario, the same initial state and the same background files
in each segment as the original (all logged in log.jsonl), and restarts each segment from its
own previous segment. What can change:
  --del-t          time step (time-step test)
  --seed-offset    random seed (Monte Carlo noise twin)
  --alpha0, --alpha0-factor
                   Dirichlet concentration of every emitted source (sibling: same bulk
                   emissions, different mixing state at emission; a large alpha0 such as 1e4
                   gives particles with the mean composition of their source)
With --emitting (for siblings), the parcels are drawn among those that emit particles, and a
parcel is replayed from its first segment with emissions, restarted from the original's state
before it. Without emissions a sibling is an exact copy. --frac is then a share of the emitting parcels.
Parcels are replayed in parallel; the segments of one parcel run in order.
"""
import argparse
import json
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

from . import partmc_io as io
from . import quota, recipe
from .ensemble import rand_init_for, run_partmc


def replay_parcel(a, pid, recs, watch=None):
    src = os.path.join(a.ens_dir, f"p{pid:05d}")
    dst = os.path.join(a.out, f"p{pid:05d}")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    for f in os.listdir(dst):
        if f.startswith("aero_emit_comp_") and (a.alpha0 or a.alpha0_factor):
            p = os.path.join(dst, f)
            t = open(p).read()

            def repl(m):
                v = a.alpha0 if a.alpha0 else float(m.group(1)) * a.alpha0_factor
                return f"dirichlet_concentration {v:.6g}"
            t = re.sub(r"dirichlet_concentration\s+(\S+)", repl, t)
            open(p, "w").write(t)
    restart = None
    out = []
    sc = json.load(open(os.path.join(src, "scenario.json")))
    opts = json.load(open(os.path.join(a.ens_dir, "options.json")))
    drawn = opts.get("gas_model", "partner") == "drawn"
    for r in sorted(recs, key=lambda r: r["seg"]):
        if watch is not None and watch.reached:
            break
        s_src = os.path.join(src, f"s{r['seg']:02d}")
        s_dst = os.path.join(dst, f"s{r['seg']:02d}")
        os.makedirs(os.path.join(s_dst, "out"))
        for f in os.listdir(s_src):
            if os.path.isfile(os.path.join(s_src, f)) and f != "partmc.log":
                shutil.copy(os.path.join(s_src, f), os.path.join(s_dst, f))
        io.unpack_segment(s_dst)        # a packed original keeps its inputs in a tar
        for f in ("inputs.tar.gz", "partmc.log"):
            if os.path.exists(os.path.join(s_dst, f)):
                os.remove(os.path.join(s_dst, f))
        spec = open(os.path.join(s_dst, "run.spec")).read()
        if a.del_t:
            spec = re.sub(r"^del_t\s+\S+", f"del_t {a.del_t:.0f}", spec, flags=re.M)
        seed = rand_init_for(r["ens"], pid, r["seg"], a.seed_offset) if a.seed_offset \
            else r["rand_init"]
        spec = re.sub(r"^rand_init\s+\S+", f"rand_init {seed}", spec, flags=re.M)
        if restart is not None:
            spec = re.sub(r"^restart_file\s+\S+", f"restart_file {restart}", spec, flags=re.M)
        open(os.path.join(s_dst, "run.spec"), "w").write(spec)
        rc, wall = run_partmc(a.exe, s_dst, a.seg_timeout)
        final = io.last_output(s_dst) if rc == 0 else None
        if final is not None and drawn:     # the driver applies the gas losses, as ensemble.py
            io.apply_gas_loss(s_dst, sc, r["seg"], opts["opts"])
        out.append(dict(pid=pid, seg=r["seg"], variant=a.variant, rc=rc, wall=round(wall, 2),
                        final=final, orig_final=r["final"]))
        if final is None:
            break
        restart = os.path.abspath(final)
    return out


def emitting_parts(a, done, recs):
    """{pid: records from the first segment with emissions} of the parcels that emit."""
    with open(os.path.join(a.ens_dir, "options.json")) as f:
        seg_h = json.load(f)["opts"]["seg_h"]
    out = {}
    for pid in done:
        k = io.first_emitting_seg(os.path.join(a.ens_dir, f"p{pid:05d}"), seg_h)
        part = [r for r in recs[pid] if k is not None and r["seg"] >= k]
        if part:                # none if the emissions would start at the end of the parcel
            out[pid] = part
    return out


def n_out(sdir):
    o = os.path.join(sdir, "out")
    return len([f for f in os.listdir(o) if f.endswith(".nc")
                and not f.endswith("_00000001.nc")]) if os.path.isdir(o) else 0


def rebuild(a, recs):
    """Records of the replayed segments found on disk, in parcel and segment order."""
    out = []
    for d in sorted(os.listdir(a.out)):
        if not re.fullmatch(r"p\d{5}", d):
            continue
        pid, found = int(d[1:]), False
        for r in sorted(recs.get(pid, []), key=lambda r: r["seg"]):
            seg = f"s{r['seg']:02d}"
            s_dst = os.path.join(a.out, d, seg)
            s_src = os.path.join(a.ens_dir, d, seg)
            if not found and not os.path.isdir(s_dst):
                continue            # --emitting starts at a later segment
            found = True
            if not os.path.isdir(s_dst) or n_out(s_dst) == 0 or n_out(s_dst) != n_out(s_src):
                break
            out.append(dict(pid=pid, seg=r["seg"], variant=a.variant, rc=0, wall=None,
                            final=io.last_output(s_dst), orig_final=r["final"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ens-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--exe", required=True)
    p.add_argument("--pids", default="")
    p.add_argument("--n-parcels", type=int, default=64)
    p.add_argument("--frac", type=float, default=0,
                   help="replay this random fraction of the finished parcels instead (siblings "
                        "for the library: a random draw keeps the parcels' sampling weights)")
    p.add_argument("--emitting", action="store_true",
                   help="only parcels with particle emissions, from the first segment that has them")
    p.add_argument("--select-seed", type=int, default=0)
    p.add_argument("--del-t", type=float, default=0)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--alpha0", type=float, default=0)
    p.add_argument("--alpha0-factor", type=float, default=0)
    p.add_argument("--jobs", type=int, default=128)
    p.add_argument("--seg-timeout", type=float, default=3600)
    p.add_argument("--rebuild", action="store_true",
                   help="write replay.jsonl from the outputs on disk and stop")
    a = p.parse_args()
    with open(os.path.join(a.ens_dir, "options.json")) as f:
        recipe.restore(json.load(f).get("recipe_settings"))
    recs = {}
    for line in open(os.path.join(a.ens_dir, "log.jsonl")):
        r = json.loads(line)
        if "pid" in r:
            recs.setdefault(r["pid"], []).append(r)
    if a.rebuild:
        res = rebuild(a, recs)
        with open(os.path.join(a.out, "replay.jsonl"), "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        print(f"{len(res)} segments of {len({r['pid'] for r in res})} parcels")
        return
    # parcels whose whole life finished without error
    done = []
    for pid, rs in recs.items():
        sc = json.load(open(os.path.join(a.ens_dir, f"p{pid:05d}", "scenario.json")))
        if len(rs) == sc["n_seg"] and all(r["rc"] == 0 for r in rs):
            done.append(pid)
    ens = recs[min(recs)][0]["ens"]
    if a.emitting:
        parts = emitting_parts(a, done, recs)
        print(f"{len(parts)} of {len(done)} finished parcels emit particles", flush=True)
        done, recs = list(parts), parts
    if a.pids:
        pids = [int(x) for x in a.pids.split(",") if not a.emitting or int(x) in recs]
    elif a.frac:
        import random
        rng = random.Random(1000003 * a.select_seed + ens)
        pids = sorted(rng.sample(sorted(done), round(a.frac * len(done))))
    else:
        # spread the choice over regimes: take parcels in turn from each regime
        by_reg = {}
        for pid in sorted(done):
            by_reg.setdefault(recs[pid][0]["regime"], []).append(pid)
        pids = []
        while len(pids) < a.n_parcels and any(by_reg.values()):
            for reg in sorted(by_reg):
                if by_reg[reg] and len(pids) < a.n_parcels:
                    pids.append(by_reg[reg].pop(0))
    watch = quota.Watch(a.out)
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "replay.jsonl")
    open(log, "w").close()
    lock = threading.Lock()

    def run(pid):
        if watch.reached:       # the replay stays incomplete; the output says why
            return
        res = replay_parcel(a, pid, recs[pid], watch)
        with lock, open(log, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(run, pids))
    with open(os.path.join(a.out, "options.json"), "w") as f:
        json.dump(vars(a), f, indent=1)


if __name__ == "__main__":
    main()
