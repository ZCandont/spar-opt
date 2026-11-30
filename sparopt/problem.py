"""The problem definition, read from one YAML file (see examples/spar/spar.yaml)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml


class Problem:
    def __init__(self, path, ask=True):
        self.path = Path(path).resolve()
        self.dir = self.path.parent
        self.cfg = yaml.safe_load(self.path.read_text())
        v = self.cfg["variables"]
        self.names = list(v)
        self.lower = np.array([v[n]["lower"] for n in self.names], float)
        self.upper = np.array([v[n]["upper"] for n in self.names], float)
        self.lam_req = self.cfg["lambda_required"]
        self.abq, self.opt = self.cfg["abaqus"], self.cfg["optimizer"]
        if "mass_formula" not in self.cfg and ask and sys.stdin.isatty():
            f = input("Mass formula in terms of %s (numpy expression, kg), or Enter to learn mass with a GP: "
                      % ", ".join(self.names)).strip()
            self.cfg["mass_formula"] = f or None
            print("Add  mass_formula: %s  to %s to skip this question." % (repr(f) if f else "null", self.path.name))
        self.mass_formula = self.cfg.get("mass_formula")

    def to_unit(self, X):
        return (np.atleast_2d(X) - self.lower) / (self.upper - self.lower)

    def from_unit(self, U):
        return self.lower + np.atleast_2d(U) * (self.upper - self.lower)

    def formula_mass(self, X):
        """Mass from the YAML formula (None if there is no formula)."""
        if not self.mass_formula:
            return None
        X = np.atleast_2d(X)
        env = {n: X[:, i] for i, n in enumerate(self.names)}
        env.update(pi=np.pi, np=np)
        return np.broadcast_to(eval(self.mass_formula, {"__builtins__": {}}, env), len(X)).astype(float)
