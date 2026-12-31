"""Build the library index: one row per state of the library, from the runs and their replays.

  python -m scenlib.export index LIB_ROOT --runs RUNS --enses 301-316 [--variants internal diverse]
                                [--test-enses 304 308 312 316] [--jobs 128]

The library is the output states at generation depth >= 2 of the production ensembles,
plus their siblings (replays of a random share of the parcels with other emission diversity).
The states stay in one tar per parcel (pNNNNN.tar, or pNNNNN.tar.gz in a compressed copy); the
index says where each state is and what it is:

  state_id      ENS_VARIANT_PID_SEG_K (K: output number within the segment, 2 or more)
  ens, variant  ensemble number; "base", or the sibling variant ("internal", "diverse")
  pid, seg, k   parcel, segment, output number
  sibling_of    state_id of the base state a sibling replays (empty for base states)
  regime        class of the leg the segment belongs to; parcel_regime: class at birth
  leg, depth    leg number; generation depth (segments of history behind the state's inputs)
  w_airmass     importance weight of the parcel back to air-mass shares (empty for strata)
  n_events      cloud or rain events in the segment
  split         suggested split, by ensemble (ensembles share no states, so no leakage)
  tar, member   parcel archive (relative to LIB_ROOT, without the .gz) and the file in it
  ...           the diagnostics of scenlib.diagnostics (number, mass, kappa, chi, ...)

Siblings get their diagnostics computed here (cached as diag_depth2.csv in the replay dir).
"""
import argparse
import json
import os
import re
import subprocess
import sys

import pandas as pd

from . import archive

_OUT = re.compile(r"/p(\d{5})/s(\d{2})/out/[^/]*_(\d{8})\.nc$")


def _enses(spec):
    out = []
    for part in spec:
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _base_recs(ens_dir):
    recs = {}
    for line in open(os.path.join(ens_dir, "log.jsonl")):
        r = json.loads(line)
        if r.get("rc") == 0 and "pid" in r:
            recs[(r["pid"], r["seg"])] = r
    return recs


def _variant_diag(vdir, base, jobs):
    """Diagnostics of a replay dir's states whose base segment is at depth >= 2 (cached)."""
    csv = os.path.join(vdir, "diag_depth2.csv")
    files = []
    for line in open(os.path.join(vdir, "replay.jsonl")):
        r = json.loads(line)
        b = base.get((r["pid"], r["seg"]))
        if r.get("rc") == 0 and r.get("final") and b and b["depth"] >= 2:
            files += [f for f in archive.list_outputs(os.path.dirname(r["final"]))
                      if not f.endswith("_00000001.nc")]
    if os.path.exists(csv) and len(pd.read_csv(csv, usecols=["file"])) == len(files):
        return pd.read_csv(csv)
    lst = os.path.join(vdir, "files_depth2.txt")
    with open(lst, "w") as f:
        f.write("\n".join(files) + "\n")
    subprocess.run([sys.executable, "-m", "scenlib.diagnostics", csv, "--list", lst,
                    "--jobs", str(jobs)], check=True)
    return pd.read_csv(csv)


def _rows(diag, ens, variant, base, rel_dir, split):
    m = diag["file"].str.extract(_OUT.pattern).astype(int)
    m.columns = ["pid", "seg", "k"]
    keep = [(p, s) in base for p, s in zip(m.pid, m.seg)]
    d, m = diag[keep].reset_index(drop=True), m[keep].reset_index(drop=True)
    meta = []
    for p, s, k, f in zip(m.pid, m.seg, m.k, d["file"]):
        b = base[(p, s)]
        sid = f"{ens}_{variant}_{p}_{s}_{k}"
        meta.append(dict(
            state_id=sid, ens=ens, variant=variant, pid=p, seg=s, k=k,
            sibling_of="" if variant == "base" else f"{ens}_base_{p}_{s}_{k}",
            regime=b["regime"], parcel_regime=b.get("parcel_regime"), leg=b.get("leg"),
            depth=b["depth"], w_airmass=b.get("w_airmass"), n_events=b.get("n_events"),
            split=split, tar=f"{rel_dir}/p{p:05d}.tar",
            member=f"p{p:05d}/s{s:02d}/out/{os.path.basename(f)}"))
    return pd.concat([pd.DataFrame(meta), d.drop(columns=["file"])], axis=1)


def build_index(a):
    parts = []
    for e in _enses(a.enses):
        name = f"ens{e:03d}"
        ens_dir = os.path.join(a.runs, name)
        base = {k: r for k, r in _base_recs(ens_dir).items() if r["depth"] >= 2}
        split = "test" if e in a.test_enses else "train"
        diag = pd.read_csv(os.path.join(ens_dir, "diag_depth2.csv"))
        parts.append(_rows(diag, e, "base", base, name, split))
        for v in a.variants:
            vdir = f"{ens_dir}_{v}"
            if not os.path.exists(os.path.join(vdir, "replay.jsonl")):
                print(f"{name}: no {v} replays", file=sys.stderr)
                continue
            parts.append(_rows(_variant_diag(vdir, base, a.jobs), e, v, base,
                               f"{name}_{v}", split))
        print(name, sum(len(p) for p in parts), "states so far", flush=True)
    idx = pd.concat(parts, ignore_index=True)
    assert idx["state_id"].is_unique
    os.makedirs(a.lib, exist_ok=True)
    idx.to_parquet(os.path.join(a.lib, "index.parquet"), index=False)
    print(json.dumps(dict(states=len(idx), by_variant=idx["variant"].value_counts().to_dict(),
                          by_split=idx["split"].value_counts().to_dict(),
                          parcels=int(idx[["ens", "pid"]].drop_duplicates().shape[0]))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=("index",))
    p.add_argument("lib")
    p.add_argument("--runs", required=True)
    p.add_argument("--enses", nargs="+", default=["301-316"])
    p.add_argument("--variants", nargs="*", default=["internal", "diverse"])
    p.add_argument("--test-enses", nargs="*", type=int, default=[304, 308, 312, 316])
    p.add_argument("--jobs", type=int, default=128)
    build_index(p.parse_args(argv))


if __name__ == "__main__":
    main()
