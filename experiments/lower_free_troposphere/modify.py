"""Change one setting in the segment inputs of a work copy.

    python modify.py SRC EXPERIMENT
"""
import glob
import os
import re
import sys

SRC, EXP = sys.argv[1:3]
segs = sorted(glob.glob(f"{SRC}/p*/s??"))


def edit(path, fn):
    if os.path.exists(path):
        t = open(path).read()
        open(path, "w").write(fn(t))


def modes(t, prefix, key, fn):
    """Apply fn to the value of key in each mode whose name starts with prefix."""
    out = []
    for block in t.split("\n\n"):
        if re.search(rf"^mode_name {prefix}", block, re.M):
            block = re.sub(rf"^({key}\s+)(\S+)", lambda m: m.group(1) + fn(float(m.group(2))), block, flags=re.M)
        out.append(block)
    return "\n\n".join(out)


n = 0
for s in segs:
    dists = [f"{s}/aero_back_dist.dat", f"{s}/aero_init_dist.dat"]
    if EXP == "noaq":            # no aqueous sulfate in cloud and rain events
        edit(f"{s}/scav.dat", lambda t: re.sub(r"^rate_aq .*$", lambda m: "rate_aq " + " ".join(
            "0.0000e+00" for _ in m.group(0).split()[1:]), t, flags=re.M))
    elif EXP == "noevents":      # no cloud or rain events at all
        edit(f"{s}/run.spec", lambda t: t.replace("do_scavenging yes\nscavenging_profile scav.dat\n", ""))
    elif EXP == "noso2":         # no SO2 in the background and initial gas
        for f in ("gas_back.dat", "gas_init.dat"):
            edit(f"{s}/{f}", lambda t: re.sub(r"^SO2 \S+", "SO2 0.000000e+00", t, flags=re.M))
    elif EXP == "accsmall":      # seed accumulation mode 0.7 times the diameter
        for f in dists:
            edit(f, lambda t: modes(t, "seed_accum", "geom_mean_diam", lambda v: f"{0.7 * v:.4e}"))
    elif EXP == "accnarrow":     # seed accumulation mode log10 sigma 0.22 -> 0.15
        for f in dists:
            edit(f, lambda t: modes(t, "seed_accum", "log10_geom_std_dev", lambda v: "0.150"))
    elif EXP == "aitnarrow":     # seed Aitken mode of air from aloft log10 sigma 0.28 -> 0.20
        for f in dists:
            edit(f, lambda t: modes(t, "seed_aitken", "log10_geom_std_dev", lambda v: "0.200" if v > 0.25 else f"{v:.3f}"))
    elif EXP == "backhalf":      # half the background aerosol (seed or pool partner)
        edit(f"{s}/aero_back_dist.dat", lambda t: re.sub(r"^num_conc_scale (\S+)", lambda m: f"num_conc_scale {0.5 * float(m.group(1)):.6g}",
                                                        modes(t, "seed_", "num_conc", lambda v: f"{0.5 * v:.4e}"), flags=re.M))
    elif EXP != "base":
        raise SystemExit(f"unknown experiment {EXP}")
    n += 1
print(f"{EXP}: {n} segments in {SRC}")
