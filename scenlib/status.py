"""Summary of an ensemble log: python -m scenlib.status RUNS/ens000"""
import collections
import json
import os
import sys


def main():
    d = sys.argv[1]
    L = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    ok = [l for l in L if l.get("rc") == 0]
    bad = [l for l in L if l.get("rc") not in (0, None)]
    print(f"{len(L)} records, {len(ok)} ok, {len(bad)} failed, "
          f"{sum('error' in l for l in L)} lane errors, last t {max(l.get('t_done', 0) for l in L)} s")
    w = collections.defaultdict(list)
    f = collections.Counter(l["regime"] for l in bad)
    for l in ok:
        w[l["regime"]].append(l["wall"])
    print(f"{'regime':22s} {'ok':>5s} {'fail':>5s} {'mean s':>8s} {'max s':>8s}")
    for k in sorted(set(w) | set(f)):
        v = w.get(k, [0])
        print(f"{k:22s} {len(w.get(k, [])):5d} {f.get(k, 0):5d} {sum(v) / len(v):8.1f} {max(v):8.1f}")
    print("depth:", sorted(collections.Counter(l["depth"] for l in ok).items()))


if __name__ == "__main__":
    main()
