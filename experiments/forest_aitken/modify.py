"""Change the dry deposition or the nucleation in the segment inputs of a work copy.

    python modify.py SRC EXPERIMENT

  depoff   no dry deposition of particles
  eps03    the scheme of Zhang et al. (2001) with eps_0 = 0.3 instead of 3 (other parameters as by default):
           0.35 cm/s at 20 nm and 0.08 cm/s at 80 nm, instead of 2.5 and 0.76
  nucoff   no nucleation
  nucx30   nucleation coefficient times 30 where nucleation is on
  nucall   as nucx30, and nucleation also where it is off, with a coefficient of 9.5e-19 m3 s-1 (30 times the
           mean of the logarithm of its range) and a growth rate of 8.8e-13 m s-1 (3.2 nm/h)
"""
import glob
import os
import re
import sys

SRC, EXP = sys.argv[1:3]
PAR = os.path.join(os.path.abspath(SRC), "drydep_eps03.dat")
if EXP == "eps03":
    with open(PAR, "w") as f:
        f.write("z_ref 20\nu_mean 5\nz_rough 0.8\nA 0.002\nalpha 1\neps_0 0.3\ngamma 0.56\nC_B 1\nC_IN 0.5\n"
                "C_IM 1\nnu 2\nbeta 2\n")
DEP = r"^loss_function drydep\ndrydep_use_defaults yes\n"
n = 0
for path in glob.glob(f"{SRC}/p*/s*/run.spec"):
    s0 = s = open(path).read()
    on = re.search(r"^do_nucleation yes", s, re.M) is not None
    if EXP == "depoff":
        s = re.sub(DEP, "loss_function none\n", s, flags=re.M)
    elif EXP == "eps03":
        s = re.sub(DEP, f"loss_function drydep\ndrydep_use_defaults no\ndrydep_params {PAR}\n", s, flags=re.M)
    elif EXP == "nucoff":
        s = re.sub(r"^do_nucleation yes\n(nucleate.*\n)+", "do_nucleation no\n", s, flags=re.M)
    elif EXP in ("nucx30", "nucall") and on:
        s = re.sub(r"^nucleate_coeff\s+(\S+)", lambda m: f"nucleate_coeff {float(m.group(1)) * 30:.4e}", s, flags=re.M)
    elif EXP == "nucall":
        s = re.sub(r"^do_nucleation no\n", "do_nucleation yes\nnucleate kinetic\nnucleate_coeff 9.4868e-19\n"
                   "nucleate_diam 3.0000e-09\nnucleate_growth_rate 8.7841e-13\n", s, flags=re.M)
    elif EXP != "nucx30":
        raise SystemExit(f"unknown experiment {EXP}")
    if s != s0:
        open(path, "w").write(s)
        n += 1
print(EXP, n, "segments changed")
