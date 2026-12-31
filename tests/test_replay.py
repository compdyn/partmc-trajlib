"""Tests of the choice of sibling parcels (replay.py --emitting), with a stand-in for PartMC."""
import json
import os
import re
import subprocess
import sys

from scenlib import partmc_io as io
from scenlib.regimes import ScenarioSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _first_by_scenario(sc):
    """The first segment with emissions, from the scenario instead of the files."""
    for leg in io.legs(sc):
        if leg["emis_h"] > 0 and any(m["mass_flux"] > 0 for s in leg["sources"] for m in s["modes"]):
            return leg.get("seg0", 0)
    return None


def _parcels(n):
    s, out = ScenarioSampler(seed=5, class_weights="airmass_sqrt"), []
    while len(out) < n:
        try:
            out.append(s.sample_parcel(6))
        except KeyError as e:       # histories without a trajectory bank have no aged_remote
            assert "aged_remote" in str(e)
    return out


def test_first_emitting_segment(tmp_path):
    got = []
    for i, sc in enumerate(_parcels(150)):
        d = str(tmp_path / f"p{i:05d}")
        io.write_parcel_files(d, sc)
        got.append(io.first_emitting_seg(d, 6))
        assert got[-1] == _first_by_scenario(sc), sc["regime"]
    # the sample has all three kinds: never, from the start, and only from a later leg
    assert None in got and 0 in got and any(g for g in got)


def _ensemble(root, scs):
    """A finished ensemble on disk, as far as replay.py reads it."""
    with open(root / "options.json", "w") as f:
        json.dump(dict(gas_model="partner", opts=dict(seg_h=6, t_output=21600)), f)
    with open(root / "log.jsonl", "w") as log:
        for pid, sc in enumerate(scs):
            p = root / f"p{pid:05d}"
            io.write_parcel_files(str(p), sc)
            (p / "scenario.json").write_text(json.dumps(sc))
            last = None
            for seg in range(sc["n_seg"]):
                out = p / f"s{seg:02d}" / "out"
                out.mkdir(parents=True)
                (out.parent / "run.spec").write_text(
                    "rand_init 1\n" + (f"restart_file {last}\n" if last else ""))
                for k in (1, 2):
                    last = out / f"seg_0001_{k:08d}.nc"
                    last.write_text("original")
                log.write(json.dumps(dict(ens=7, pid=pid, seg=seg, regime=sc["regime"], rc=0,
                                          rand_init=1, final=str(last))) + "\n")


def test_siblings_start_at_the_first_emission(tmp_path):
    ens, out = tmp_path / "ens007", tmp_path / "ens007_internal"
    ens.mkdir()
    scs = _parcels(40)
    first = [_first_by_scenario(sc) for sc in scs]
    _ensemble(ens, scs)
    exe = tmp_path / "partmc"
    exe.write_text("#!/bin/sh\nfor k in 1 2; do echo new > out/seg_0001_0000000$k.nc; done\n")
    exe.chmod(0o755)
    cmd = [sys.executable, "-m", "scenlib.replay", "--ens-dir", str(ens), "--out", str(out),
           "--variant", "internal", "--exe", str(exe), "--jobs", "8", "--alpha0", "1e4",
           "--emitting"]
    r = subprocess.run(cmd + ["--frac", "1"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    key = lambda x: (x["pid"], x["seg"])
    recs = sorted((json.loads(x) for x in open(out / "replay.jsonl")), key=key)
    assert [key(x) for x in recs] == [(p, s) for p, f in enumerate(first) if f is not None
                                      for s in range(f, scs[p]["n_seg"])]
    for x in recs:
        p = f"p{x['pid']:05d}"
        spec = (out / p / f"s{x['seg']:02d}" / "run.spec").read_text()
        m = re.search(r"restart_file (\S+)", spec)
        if x["seg"] == 0:
            assert m is None
        else:           # from the original before the first replayed segment, then from its own
            assert str(ens if x["seg"] == first[x["pid"]] else out) + "/" in m.group(1)
            assert f"/s{x['seg'] - 1:02d}/" in m.group(1)
    # --rebuild finds the same segments on disk
    r = subprocess.run(cmd + ["--rebuild"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    again = sorted((json.loads(x) for x in open(out / "replay.jsonl")), key=key)
    assert [key(x) for x in again] == [key(x) for x in recs]
