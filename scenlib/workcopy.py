"""Work copy of some parcels of a packed ensemble, for replays with changed inputs.

  python -m scenlib.workcopy ENS_DIR OUT --pids 80,267,307 [--last-seg FILE.json]

Unpacks the parcels and the inputs of their segments into OUT/src, with a log.jsonl of these parcels
only. The input files name the pool states that a segment dilutes with or starts from. Those states are
extracted into OUT/pool, and the inputs of the copy point there. The ensemble itself is only read.
--last-seg gives the last segment to replay of each parcel ({"pid": seg}); the later ones are left out of
the log. A changed input file in OUT/src then takes effect in scenlib.replay --ens-dir OUT/src.
"""
import argparse
import json
import os
import re
import shutil
import tarfile


def records(ens_dir):
    """{pid: records of its segments} from the log of an ensemble."""
    recs = {}
    for line in open(os.path.join(ens_dir, "log.jsonl")):
        r = json.loads(line)
        if "pid" in r:
            recs.setdefault(r["pid"], []).append(r)
    return recs


def finished(recs):
    """Parcels without a failed segment, in order."""
    return sorted(p for p, rs in recs.items() if all(r["rc"] == 0 for r in rs))


def make(ens_dir, out, pids, last_seg=None):
    """Write OUT/src and OUT/pool; see the module docstring."""
    src, pool = os.path.join(out, "src"), os.path.join(out, "pool")
    os.makedirs(src)
    os.makedirs(pool)
    recs = records(ens_dir)
    with open(os.path.join(src, "log.jsonl"), "w") as f:
        for p in pids:
            for r in recs[p]:
                if last_seg is None or r["seg"] <= last_seg[p]:
                    f.write(json.dumps(r) + "\n")
    shutil.copy(os.path.join(ens_dir, "options.json"), src)
    # the directory of the ensemble as the inputs name it (it may have been moved since)
    home = os.path.dirname(re.sub(r"/p\d{5}/s\d\d/out/[^/]*$", "/x", recs[pids[0]][0]["final"]))
    ref = re.compile(re.escape(home) + r"/(p\d{5}/s\d{2}/out/[^\s\"']+\.nc)")
    for p in pids:
        with tarfile.open(os.path.join(ens_dir, f"p{p:05d}.tar")) as t:
            t.extractall(src, filter="data")
        pdir = os.path.join(src, f"p{p:05d}")
        for s in sorted(d for d in os.listdir(pdir) if re.fullmatch(r"s\d\d", d)):
            sdir = os.path.join(pdir, s)
            packed = os.path.join(sdir, "inputs.tar.gz")
            if os.path.exists(packed):
                with tarfile.open(packed) as t:
                    t.extractall(sdir, filter="data")
                os.remove(packed)
            for name in os.listdir(sdir):
                path = os.path.join(sdir, name)
                if not os.path.isfile(path):
                    continue
                try:
                    txt = open(path).read()
                except UnicodeDecodeError:
                    continue
                members = set(ref.findall(txt))
                for m in members:
                    if not os.path.exists(os.path.join(pool, m)):
                        with tarfile.open(os.path.join(ens_dir, m.split("/")[0] + ".tar")) as t:
                            t.extract(m, pool, filter="data")
                    txt = txt.replace(f"{home}/{m}", os.path.join(os.path.abspath(pool), m))
                if members:
                    open(path, "w").write(txt)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ens_dir")
    p.add_argument("out")
    p.add_argument("--pids", required=True)
    p.add_argument("--last-seg")
    a = p.parse_args()
    last = {int(k): v for k, v in json.load(open(a.last_seg)).items()} if a.last_seg else None
    make(a.ens_dir, a.out, [int(x) for x in a.pids.split(",")], last)


if __name__ == "__main__":
    main()
