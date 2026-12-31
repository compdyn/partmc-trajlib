"""Tests of the watchdog of the scratch quota (quota.py)."""
import json
import os
import subprocess
import sys
import time

import pytest

from scenlib import quota

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = """Disk quotas for usr someone (uid 1):
     Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace
      /pscratch {kb}  21474836480 32212254720       - {files}  10000000 11000000       -
uid 1 is using default block quota setting
"""
GIB16 = 16 * 2**30      # 16 TiB in kB


def test_parse():
    files, tib = quota.parse(TEXT.format(kb="11451471872", files="7122136"))
    assert files == 7122136 and abs(tib - 10.665) < 1e-3
    assert quota.parse(TEXT.format(kb=f"{GIB16}*", files="10000001*")) == (10000001, 16.0)
    with pytest.raises(ValueError):
        quota.parse("")


def test_limits():
    assert not quota.above(7_999_999, 14.99)
    assert quota.above(8_000_000, 1.0) and quota.above(1, 15.0)


def _fails():
    raise OSError("no lfs")


def test_refuses_to_start_above_the_limit_or_unread():
    with pytest.raises(SystemExit, match="15.55 TiB"):
        quota.Watch("/pscratch/x", read=lambda: (7_450_000, 15.55))
    with pytest.raises(SystemExit, match="cannot be read"):
        quota.Watch("/pscratch/x", read=_fails)
    assert quota.Watch("/elsewhere/x", read=_fails).reached is None


def test_stops_when_the_limit_is_reached_later():
    use, reasons = [(7_000_000, 14.0)], []
    w = quota.Watch("/pscratch/x", read=lambda: use[0], every=0.01, on_stop=reasons.append)
    time.sleep(0.1)
    assert w.reached is None and not reasons
    use[0] = (8_100_000, 14.0)
    time.sleep(0.2)
    assert w.reached and len(reasons) == 1 and "8.10M files" in reasons[0]


def test_unread_quota_stops_only_after_several_failures():
    w = quota.Watch("/pscratch/x", read=lambda: (1, 1.0), every=1e6)
    w.read = _fails
    for i in range(quota.MAX_FAILED - 1):
        w.check()
        assert w.reached is None
    w.check()
    assert w.reached


def test_ensemble_stops_itself(tmp_path):
    """The driver with a stand-in for PartMC, on a path that counts as scratch: it stops long
    before its wall limit, finishes the running segments and writes the reason."""
    lfs = tmp_path / "bin" / "lfs"
    lfs.parent.mkdir()
    n = tmp_path / "n"
    mount = os.path.realpath(tmp_path)
    # below the limit for the first two readings, then above it
    lfs.write_text(f"#!/bin/sh\necho x >> {n}\n"
                   f"if [ $(wc -l < {n}) -gt 2 ]; then f=8000001; else f=100; fi\n"
                   f"echo {mount} 1000 1 1 - $f 1 1 -\n")
    exe = tmp_path / "partmc"
    exe.write_text("#!/bin/sh\nsleep 0.5\nexit 1\n")
    lfs.chmod(0o755)
    exe.chmod(0o755)
    code = ("import sys\nfrom scenlib import quota, ensemble\n"
            f"quota.MOUNT = {mount!r}\nquota.EVERY = 1.0\n"
            "quota.usage.__globals__['MOUNT'] = quota.MOUNT\n"
            "quota.parse.__defaults__ = (quota.MOUNT,)\n"
            "quota.Watch.__init__.__defaults__ = (quota.usage, 1.0, None)\n"
            f"sys.argv = ['e', '--root', {str(tmp_path / 'runs')!r}, '--exe', {str(exe)!r},"
            " '--lanes', '2', '--mixing', 'uniform', '--wall-limit', '60']\n"
            "ensemble.main()\n")
    t0 = time.time()
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env=dict(os.environ, PATH=f"{lfs.parent}:{os.environ['PATH']}"),
                         timeout=90)
    assert out.returncode == 0, out.stderr
    assert time.time() - t0 < 45
    ens = tmp_path / "runs" / "ens000"
    assert "8.00M files" in (ens / "stopped.txt").read_text()
    recs = [json.loads(x) for x in open(ens / "log.jsonl")]
    assert recs and all("rc" in r for r in recs)
