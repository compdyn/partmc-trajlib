"""Round trip of scenlib.archive: pack parcels, read states from the tars, unpack."""
import json
import os

import netCDF4
import numpy as np

from scenlib import archive


def _make_ens(root):
    ens = os.path.join(root, "ens900")
    recs = []
    for pid in (1, 2):
        for seg in (0, 1):
            out = os.path.join(ens, f"p{pid:05d}", f"s{seg:02d}", "out")
            os.makedirs(out)
            open(os.path.join(out, "..", "inputs.tar.gz"), "wb").write(os.urandom(100))
            for k in (2, 3):
                with netCDF4.Dataset(os.path.join(out, f"x_0001_{k:08d}.nc"), "w") as d:
                    d.createDimension("n", 3)
                    d.createVariable("v", "f8", ("n",))[:] = np.arange(3) + 10 * pid + seg + k
            recs.append(dict(pid=pid, seg=seg, rc=0, depth=seg,
                             final=os.path.join(out, "x_0001_00000003.nc")))
    with open(os.path.join(ens, "log.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return ens, recs


def test_round_trip(tmp_path):
    ens, recs = _make_ens(str(tmp_path))
    before = {r["final"]: archive.read_bytes(r["final"]) for r in recs}
    lists = {r["final"]: archive.list_outputs(os.path.dirname(r["final"])) for r in recs}
    archive.main(["pack", ens, "--jobs", "2", "--force"])
    assert sorted(os.listdir(ens)) == ["log.jsonl", "p00001.tar", "p00002.tar"]
    archive._TARS.clear()
    for r in recs:
        assert archive.exists(r["final"])
        assert archive.read_bytes(r["final"]) == before[r["final"]]
        assert archive.list_outputs(os.path.dirname(r["final"])) == lists[r["final"]]
        with archive.open_nc(r["final"]) as d:
            assert d.variables["v"][0] == 10 * r["pid"] + r["seg"] + 3
    assert not archive.exists(os.path.join(ens, "p00001", "s00", "out", "nope.nc"))
    archive._TARS.clear()
    archive.main(["unpack", ens])
    for r in recs:
        assert os.path.exists(r["final"])
        assert open(r["final"], "rb").read() == before[r["final"]]


def test_pack_refuses_busy(tmp_path):
    ens, _ = _make_ens(str(tmp_path))
    try:
        archive.main(["pack", ens])
    except SystemExit as e:
        assert "still running" in str(e)
    else:
        raise AssertionError("packed a busy ensemble")
