"""Optimizer with FEA replaced by a known lambda that the training mesh over-predicts by 10 %.

It must recalibrate B and finish with a verified lambda inside the target layer, within 2 % of
the true minimum mass: on the spar (2 variables, mass formula) and on a 4-variable problem
whose mass is learned by the GP.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from sparopt import optimizer, runner
from sparopt.problem import Problem

SPAR = Path(__file__).parents[1] / "examples" / "spar" / "spar.yaml"
MESH_ERR = 1.10


def spar_lambda(X):                       # same trend as the real spar runs: flange dominates
    return 0.62 * (X[:, 0] * 1e3) ** 0.85 * (X[:, 1] * 1e3) ** 0.17


def lambda_4d(X):
    return 0.7 * X[:, 0] ** 0.8 * X[:, 1] ** 0.3 * (1 + X[:, 2]) ** 0.5 * (1 + 0.2 * X[:, 3])


def mass_4d(X):
    return X[:, 0] + 0.5 * X[:, 1] + 0.8 * X[:, 2] + 0.3 * X[:, 3]


def setup(tmp_path, monkeypatch, cfg, true_lambda, true_mass, seeds):
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    prob = Problem(tmp_path / "p.yaml", ask=False)

    def fake_evaluate(prob_, x, source, mesh=None):
        mesh = mesh or prob_.abq["mesh_size"]
        X = np.atleast_2d(x)
        lam = true_lambda(X)[0] * (MESH_ERR if mesh == prob_.abq["mesh_size"] else 1.0)
        fm = prob_.formula_mass(X)
        m = true_mass(X)[0]
        row = {"run_id": runner.run_id(prob_, X[0], mesh), **dict(zip(prob_.names, X[0])),
               "mass": fm[0] if fm is not None else m, "abaqus_mass": m, "lambda1": lam,
               "source": source, "status": "ok", "mesh_size": mesh}
        t = runner.load_table(prob_)
        pd.concat([t, pd.DataFrame([row])]).to_csv(runner.table_path(prob_), index=False)
        return row
    monkeypatch.setattr(runner, "evaluate", fake_evaluate)
    for x in seeds:
        fake_evaluate(prob, x, "seed")
    return prob


def check(prob, out, true_lambda, true_mass):
    assert out is not None and prob.lam_req <= out["verified"]["lambda1"] <= prob.opt["target_factor"] * prob.lam_req
    X = prob.from_unit(np.random.default_rng(0).random((400_000, len(prob.names))))
    assert out["best"]["mass"] <= 1.02 * true_mass(X)[true_lambda(X) >= prob.lam_req].min()


def test_spar_two_variables(tmp_path, monkeypatch):
    cfg = yaml.safe_load(SPAR.read_text())
    cfg["optimizer"]["boundary_factor"] = 1.2
    prob0 = Problem(SPAR, ask=False)
    seeds = [[a / 1e3, b / 1e3] for a, b in [(5, 4), (3, 5.2), (4.5, 3.2), (6, 2), (3.5, 2.4), (7, 2.8), (2.5, 2), (3, 1.5)]]
    prob = setup(tmp_path, monkeypatch, cfg, spar_lambda, prob0.formula_mass, seeds)
    check(prob, optimizer.run(prob), spar_lambda, prob0.formula_mass)


def test_four_variables_mass_from_gp(tmp_path, monkeypatch):
    cfg = yaml.safe_load(SPAR.read_text())
    cfg["variables"] = {n: {"lower": 0.2, "upper": 1.0} for n in ("a", "b", "c", "d")}
    cfg["lambda_required"] = 0.5
    cfg["mass_formula"] = None
    cfg["optimizer"].update(boundary_factor=1.2, max_runs=25)
    seeds = np.random.default_rng(1).uniform(0.2, 1.0, (16, 4))
    prob = setup(tmp_path, monkeypatch, cfg, lambda_4d, mass_4d, seeds)
    check(prob, optimizer.run(prob), lambda_4d, mass_4d)


def test_spar_mass_formula_matches_abaqus():
    prob = Problem(SPAR, ask=False)
    t = runner.load_table(prob)
    np.testing.assert_allclose(prob.formula_mass(t[prob.names].to_numpy()), t["abaqus_mass"], rtol=1e-3)
