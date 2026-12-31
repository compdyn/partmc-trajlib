"""Archive finished ensembles as one tar per parcel, and read states from either layout.

  python -m scenlib.archive pack ENS_DIR [--jobs N] [--force]
  python -m scenlib.archive unpack ENS_DIR [PID ...]
  python -m scenlib.archive check ENS_DIR

A finished ensemble holds one directory per parcel (pNNNNN/sSS/...), with a few files per
segment. `pack` turns each parcel directory into pNNNNN.tar (uncompressed: the outputs are
already compact and stay quick to read), checks that every file is in the tar with its size,
and only then removes the directory. This cuts the file count of an ensemble by about 60 times
and loses nothing; `unpack` restores the directories.

Paths stay as written in log.jsonl and the diagnostics tables (the unpacked form). `open_nc`
and `list_outputs` accept such a path and read it from the directory if it exists, otherwise
from the parcel's tar, so the analysis tools work on both layouts.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor

_PARCEL = re.compile(r"^p\d{5}$")
_TARS = {}            # tar path -> (TarFile, {member name: TarInfo}), per process


def _split(path):
    """Logical path -> (tar path, member name), or None if no parcel directory is in it."""
    parts = os.path.normpath(path).split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if _PARCEL.match(parts[i]):
            ens = os.sep.join(parts[:i]) or os.sep
            return os.path.join(ens, parts[i] + ".tar"), "/".join(parts[i:])
    return None


def _tar(tpath):
    if tpath not in _TARS:
        if len(_TARS) > 64:
            for t, _ in _TARS.values():
                t.close()
            _TARS.clear()
        t = tarfile.open(tpath)
        _TARS[tpath] = (t, {m.name: m for m in t.getmembers()})
    return _TARS[tpath]


def read_bytes(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    s = _split(path)
    if s is None or not os.path.exists(s[0]):
        raise FileNotFoundError(path)
    t, members = _tar(s[0])
    if s[1] not in members:
        raise FileNotFoundError(path)
    return t.extractfile(members[s[1]]).read()


def exists(path):
    if os.path.exists(path):
        return True
    s = _split(path)
    return s is not None and os.path.exists(s[0]) and s[1] in _tar(s[0])[1]


def open_nc(path):
    """netCDF4.Dataset for a state, from its file or from its parcel's tar."""
    import netCDF4
    if os.path.exists(path):
        return netCDF4.Dataset(path)
    return netCDF4.Dataset(os.path.basename(path), memory=read_bytes(path))


def list_outputs(out_dir):
    """Sorted .nc file paths (logical form) in a segment's out directory, from either layout."""
    if os.path.isdir(out_dir):
        return [os.path.join(out_dir, f) for f in sorted(os.listdir(out_dir)) if f.endswith(".nc")]
    s = _split(out_dir)
    if s is None or not os.path.exists(s[0]):
        return []
    _, members = _tar(s[0])
    pre = s[1].rstrip("/") + "/"
    names = sorted(n for n in members if n.startswith(pre) and n.endswith(".nc")
                   and "/" not in n[len(pre):])
    return [os.path.join(out_dir, n[len(pre):]) for n in names]


def _walk(pdir):
    """{relative name: size} for every file, and the set of directories, under a parcel dir."""
    base = os.path.dirname(pdir)
    files, dirs = {}, set()
    for root, ds, fs in os.walk(pdir):
        dirs.add(os.path.relpath(root, base))
        for f in fs:
            p = os.path.join(root, f)
            if os.path.islink(p):
                raise ValueError(f"link in parcel: {p}")
            files[os.path.relpath(p, base)] = os.path.getsize(p)
    return files, dirs


def pack_parcel(pdir):
    tpath = pdir + ".tar"
    tmp = tpath + ".part"
    files, dirs = _walk(pdir)
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as t:
        t.add(pdir, arcname=os.path.basename(pdir))
    with tarfile.open(tmp) as t:
        got = {m.name: m.size for m in t.getmembers() if m.isfile()}
        got_dirs = {m.name for m in t.getmembers() if m.isdir()}
    if got != files or got_dirs != dirs:
        os.remove(tmp)
        raise RuntimeError(f"tar of {pdir} does not match the directory; nothing removed")
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, tpath)
    shutil.rmtree(pdir)
    return len(files) + len(dirs)


def unpack_parcel(tpath):
    with tarfile.open(tpath) as t:
        t.extractall(os.path.dirname(tpath), filter="data")
    os.remove(tpath)


def _busy(ens):
    log = os.path.join(ens, "log.jsonl")
    return os.path.exists(log) and time.time() - os.path.getmtime(log) < 900


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=("pack", "unpack", "check"))
    p.add_argument("ens")
    p.add_argument("pids", nargs="*", type=int)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--force", action="store_true", help="pack even if the log changed recently")
    a = p.parse_args(argv)
    ens = os.path.abspath(a.ens)
    if a.cmd == "pack":
        if _busy(ens) and not a.force:
            sys.exit(f"{ens}: log.jsonl changed in the last 15 min; is the ensemble still running?")
        dirs = sorted(os.path.join(ens, d) for d in os.listdir(ens)
                      if _PARCEL.match(d) and os.path.isdir(os.path.join(ens, d))
                      and (not a.pids or int(d[1:]) in a.pids))
        n = 0
        with ProcessPoolExecutor(a.jobs) as ex:
            for k in ex.map(pack_parcel, dirs, chunksize=8):
                n += k
        print(json.dumps(dict(ens=ens, parcels=len(dirs), entries_packed=n)))
    elif a.cmd == "unpack":
        tars = sorted(os.path.join(ens, d) for d in os.listdir(ens)
                      if d.endswith(".tar") and _PARCEL.match(d[:-4])
                      and (not a.pids or int(d[1:6]) in a.pids))
        for t in tars:
            unpack_parcel(t)
        print(json.dumps(dict(ens=ens, parcels=len(tars))))
    else:
        n_dir = sum(1 for d in os.listdir(ens) if _PARCEL.match(d))
        n_tar = sum(1 for d in os.listdir(ens) if d.endswith(".tar") and _PARCEL.match(d[:-4]))
        missing = 0
        for line in open(os.path.join(ens, "log.jsonl")):
            r = json.loads(line)
            if r.get("rc") == 0 and r.get("final"):
                missing += not exists(r["final"])
        print(json.dumps(dict(ens=ens, parcel_dirs=n_dir, parcel_tars=n_tar,
                              finals_missing=missing)))


if __name__ == "__main__":
    main()
