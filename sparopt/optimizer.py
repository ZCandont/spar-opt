"""Minimize mass s.t. lambda_1 >= lambda_required, with a GP surrogate of lambda_1 and FEA.

Two meshes: a cheap TRAINING mesh (abaqus.mesh_size) the GP learns from, and a finer VERIFY
mesh (optimizer.verify_mesh). The training mesh over-predicts lambda, so:

  B (boundary layer)  on the training mesh the GP must reach lambda >= B * lambda_required
  T (target layer)    the verified lambda must land in [lambda_required, T * lambda_required]

A round = inner loop of constrained-EI proposals + training-mesh FEA, then the best design is
re-run on the verify mesh. Inside the target layer -> converged. Otherwise B is recalibrated
from the observed mesh ratio (aiming at the middle of the target layer) and a new round runs.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc

from . import runner
from .gp import GP

N_CANDIDATES = 2**14   # quasi-random candidate designs per proposal; the best few are refined locally
SAME_DESIGN = 0.005    # proposals closer than this (in [0,1]^d) to an evaluated design stop the loop


def prob_feasible(mu, sd, lam_min):
    """P(lambda >= lam_min) under the GP posterior on log(lambda)."""
    return norm.cdf((mu - np.log(lam_min)) / np.maximum(sd, 1e-12))


def constrained_ei(mass, best_mass, mu, sd, lam_min):
    """Expected mass saving over the best feasible design, times P(feasible)."""
    return np.maximum(best_mass - mass, 0.0) * prob_feasible(mu, sd, lam_min)


def mass_model(prob):
    """Mass at any design: the YAML formula, or a GP fitted to the mass Abaqus reported."""
    if prob.mass_formula:
        return prob.formula_mass
    t = runner.load_table(prob)
    t = t[t["status"] == "ok"]
    gp = GP(noise_floor=1e-4).fit(prob.to_unit(t[prob.names].to_numpy(float)), np.log(t["abaqus_mass"]))
    return lambda X: np.exp(gp.predict(prob.to_unit(X))[0])


def best_feasible(rows, lam_min):
    """Lightest run with lambda_1 >= lam_min (None if there is none)."""
    ok = rows[rows["lambda1"] >= lam_min]
    return ok.loc[ok["mass"].idxmin()] if len(ok) else None


def propose(prob, lam_min):
    """Fit the GP to the training runs and return the next design + diagnostics."""
    U, y, rows = runner.training_set(prob)
    gp = GP(noise_floor=prob.opt["noise_floor"]).fit(U, y)
    mass = mass_model(prob)
    best = best_feasible(rows, lam_min)

    def score(Uc):
        Uc = np.atleast_2d(Uc)
        mu, sd = gp.predict(Uc)
        if best is None:                      # nothing feasible yet: look for feasibility first
            return prob_feasible(mu, sd, lam_min)
        return constrained_ei(mass(prob.from_unit(Uc)), best["mass"], mu, sd, lam_min)

    d = len(prob.names)
    Uc = qmc.Sobol(d, seed=0).random(N_CANDIDATES)
    s = score(Uc)
    for i in np.argsort(s)[-3:]:              # refine the 3 best candidates locally
        r = minimize(lambda u: -score(u)[0], Uc[i], method="L-BFGS-B", bounds=[(0, 1)] * d)
        if -r.fun > s.max():
            Uc, s = np.vstack([Uc, r.x]), np.append(s, -r.fun)
    i = int(np.argmax(s))
    u = Uc[i]
    mu, sd = gp.predict(u[None])
    return {"x": prob.from_unit(u)[0], "u": u, "score": float(s[i]), "mass": float(mass(prob.from_unit(u))[0]),
            "lam_pred": float(np.exp(mu[0])), "pof": float(prob_feasible(mu, sd, lam_min)[0]), "best": best,
            "U": U, "theta": np.exp(gp.theta)}


def fmt(prob, x):
    return ", ".join("%s %.4g" % (n, v) for n, v in zip(prob.names, x))


def inner_loop(prob, lam_min, dry_run=False):
    """Constrained-EI loop on the training mesh until a stopping rule fires. Returns the best run."""
    opt, stall = prob.opt, 0
    for it in range(opt["max_runs"]):
        p = propose(prob, lam_min)
        best_mass = p["best"]["mass"] if p["best"] is not None else np.inf
        print("  [%d] next %s | mass %.4g | GP lambda %.3f, P(>= %.3f) %.2f | acq %.4g | best mass %.4g"
              % (it, fmt(prob, p["x"]), p["mass"], p["lam_pred"], lam_min, p["pof"], p["score"], best_mass))
        if dry_run:
            return None
        if len(p["U"]) and np.min(np.linalg.norm(p["U"] - p["u"], axis=1)) < SAME_DESIGN:
            print("  stop: proposal is an already-evaluated design"); break
        if np.isfinite(best_mass):
            stall = stall + 1 if p["score"] < opt["ei_tol_rel"] * best_mass else 0
            if stall >= opt["patience"]:
                print("  stop: max cEI < %g %% of best mass for %d iterations" % (100 * opt["ei_tol_rel"], stall)); break
        row = runner.evaluate(prob, p["x"], "infill")
        print("       FEA lambda %.4f (%s)" % (row["lambda1"], row["status"]))
        if row["status"] != "ok":
            print("  stop: FEA failed at this design (see its run folder)"); break
    else:
        print("  stop: FEA budget of %d runs used" % opt["max_runs"])
    return best_feasible(runner.training_set(prob)[2], lam_min)


def verify(prob, best):
    """Re-run a design on the verify mesh (never used for training)."""
    return runner.evaluate(prob, best[prob.names].to_numpy(float), "verify", mesh=prob.opt["verify_mesh"])


def run(prob, dry_run=False):
    lam_req, B, T = prob.lam_req, prob.opt["boundary_factor"], prob.opt["target_factor"]
    for rnd in range(1 if dry_run else prob.opt["max_rounds"]):
        print("Round %d: B = %.4f -> GP boundary lambda >= %.4f on the %g m training mesh"
              % (rnd + 1, B, B * lam_req, prob.abq["mesh_size"]))
        best = inner_loop(prob, B * lam_req, dry_run)
        if dry_run:
            return None
        if best is None:
            print("no design reaches the boundary layer; stopping"); return None
        v = verify(prob, best)
        if v["status"] != "ok":
            print("verification FEA failed; stopping"); return None
        ok = lam_req <= v["lambda1"] <= T * lam_req
        print("  verify %s, mass %.4g: lambda %.4f (training mesh %.4f) -> %s [%.3f, %.3f]"
              % (fmt(prob, best[prob.names]), best["mass"], v["lambda1"], best["lambda1"],
                 "IN target layer" if ok else "OUTSIDE target layer", lam_req, T * lam_req))
        if ok:
            print("\nCONVERGED: %s | mass %.4g | verified lambda %.4f | B = %.4f"
                  % (fmt(prob, best[prob.names]), best["mass"], v["lambda1"], B))
            return {"best": best, "verified": v, "B": B}
        B = best["lambda1"] / v["lambda1"] * (1 + T) / 2     # aim at the middle of the target layer
        print("  NOT CONVERGED: mesh ratio %.3f -> next round B = %.4f" % (best["lambda1"] / v["lambda1"], B))
    print("\nNOT CONVERGED after %d round(s)" % (rnd + 1))
    return None
