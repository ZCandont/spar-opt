"""Command line.

    python -m sparopt run    examples/spar/spar.yaml             # rounds of (cEI loop -> verify -> recalibrate B)
    python -m sparopt run    examples/spar/spar.yaml --dry-run   # fit the GP, print the next design, no FEA
    python -m sparopt verify examples/spar/spar.yaml             # verify the current best design only
    python -m sparopt eval   examples/spar/spar.yaml t_f=0.005 t_w=0.004 [--mesh 0.005]   # one FEA run
"""
import argparse

from . import optimizer, runner
from .problem import Problem

a = argparse.ArgumentParser(prog="sparopt")
a.add_argument("command", choices=["run", "verify", "eval"])
a.add_argument("config")
a.add_argument("values", nargs="*", help="eval only: name=value for every design variable")
a.add_argument("--dry-run", action="store_true")
a.add_argument("--mesh", type=float, help="eval only: mesh size (default: training mesh)")
a = a.parse_args()
prob = Problem(a.config)

if a.command == "run":
    optimizer.run(prob, a.dry_run)
elif a.command == "verify":
    lam_min = prob.opt["boundary_factor"] * prob.lam_req
    print(optimizer.verify(prob, optimizer.best_feasible(runner.training_set(prob)[2], lam_min)))
else:
    v = dict(s.split("=") for s in a.values)
    print(runner.evaluate(prob, [float(v[n]) for n in prob.names], "manual", a.mesh))
