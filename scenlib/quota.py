"""Watchdog of the shared scratch quota: a run stops itself when scratch gets too full.

The quota of /pscratch at NERSC counts all files of a user, and a full quota makes all running jobs
of the user fail. The runs therefore stop at MAX_FILES files or MAX_TIB TiB in total. Each ensemble or replay watches the
quota from its own process: it never cancels a job, starts no new segment once the limit is
reached, and lets the running segments finish. It also refuses to start above the limit. If
the quota cannot be read, it counts as reached (at the start at once, later after MAX_FAILED
attempts in a row).

  python -m scenlib.quota          print the use and the limits; exit code 1 above a limit

Runs outside /pscratch are not watched.
"""
import getpass
import os
import subprocess
import sys
import threading
import time

MOUNT = "/pscratch"
MAX_FILES = 8_000_000
MAX_TIB = 15.0
EVERY = 120.0       # seconds between checks
MAX_FAILED = 3


def parse(text, mount=MOUNT):
    """(files, TiB) in use, from the output of `lfs quota -u USER MOUNT`."""
    for line in text.splitlines():
        t = line.split()
        if t and t[0] == mount and len(t) >= 6:     # a * marks a value above its quota
            return int(t[5].strip("*[]")), int(t[1].strip("*[]")) / 2**30
    raise ValueError("no line of " + mount + " in the output of lfs quota")


def usage():
    r = subprocess.run(["lfs", "quota", "-u", getpass.getuser(), MOUNT], capture_output=True,
                       text=True, timeout=60)
    return parse(r.stdout)


def above(files, tib):
    return files >= MAX_FILES or tib >= MAX_TIB


def describe(files, tib):
    return (f"scratch: {files / 1e6:.2f}M files, {tib:.2f} TiB in total "
            f"(limits {MAX_FILES / 1e6:.1f}M, {MAX_TIB:g} TiB)")


class Watch:
    """Watches the quota while a run writes to path. `reached` is None, or the reason to stop."""

    def __init__(self, path, read=usage, every=EVERY, on_stop=None):
        self.reached = None
        self.read, self.every, self.on_stop = read, every, on_stop
        self.failed = 0
        if not any((f(path) + "/").startswith(MOUNT + "/")
                   for f in (os.path.abspath, os.path.realpath)):
            return
        self.failed = MAX_FAILED - 1        # at the start, one failed reading is enough
        self.check()
        if self.reached:
            raise SystemExit("not started: " + self.reached)
        threading.Thread(target=self._loop, daemon=True).start()

    def check(self):
        try:
            files, tib = self.read()
        except Exception as e:
            self.failed += 1
            if self.failed >= MAX_FAILED:
                self.reached = f"the scratch quota cannot be read ({e!r})"
            return
        self.failed = 0
        if above(files, tib):
            self.reached = describe(files, tib)

    def _loop(self):
        while not self.reached:
            time.sleep(self.every)
            self.check()
        print(time.strftime("%F %T"), "stopping:", self.reached, flush=True)
        if self.on_stop:
            self.on_stop(self.reached)


if __name__ == "__main__":
    use = usage()
    print(describe(*use))
    sys.exit(above(*use))
