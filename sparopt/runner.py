"""Evaluate one design with Abaqus.

Each run gets <config dir>/runs/<run_id>/ (params.json -> results.json). A folder that already
has results.json is never re-run or overwritten. Every successful run is appended to
<config dir>/results.csv, the one table the GP learns from.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ABQ_SCRIPT = Path(__file__).parent / "abaqus" / "run_model.py"


def table_path(prob):
    return prob.dir / "results.csv"


def load_table(prob) -> pd.DataFrame:
    p = table_path(prob)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def run_id(prob, x, mesh):
    s = "_".join("%s%.6g" % (n, v) for n, v in zip(prob.names, x)) + "_m%g" % mesh
    return s.replace(".", "p").replace("-", "m")


def evaluate(prob, x, source, mesh=None) -> dict:
    x = np.asarray(x, float)
    mesh = mesh or prob.abq["mesh_size"]
    rid = run_id(prob, x, mesh)
    d = prob.dir / "runs" / rid
    d.mkdir(parents=True, exist_ok=True)
    res_file = d / "results.json"
    fail = {"run_id": rid, **dict(zip(prob.names, x)), "lambda1": np.nan}

    if not res_file.exists():
        abq = {**prob.abq, "mesh_size": mesh, "model": str((prob.dir / prob.abq["model"]).resolve())}
        params = {"x": dict(zip(prob.names, x)), "abaqus": abq, "model_params": prob.cfg.get("model_params", {})}
        (d / "params.json").write_text(json.dumps(params, indent=2))
        t0 = time.time()
        win = os.name == "nt"                       # abaqus is a .bat on Windows -> needs the shell
        cmd = [abq["command"], "cae", "noGUI=%s" % ABQ_SCRIPT, "--", "params.json"]
        subprocess.run(" ".join(cmd) if win else cmd, cwd=d, shell=win)
        if not res_file.exists():                   # Abaqus failed (see abaqus.rpy); a retry re-runs it
            return {**fail, "status": "failed"}
        res = json.loads(res_file.read_text())
        res["wall_time_s"] = round(time.time() - t0, 2)
        if res["status"] != "ok":                   # e.g. license lost: keep the folder retryable
            res_file.with_name("results_failed.json").write_text(json.dumps(res, indent=2))
            res_file.unlink()
            return {**fail, "status": res["status"]}
        res_file.write_text(json.dumps(res, indent=2))
    res = json.loads(res_file.read_text())

    fm = prob.formula_mass(x)
    row = {"run_id": rid, **dict(zip(prob.names, x)),
           "mass": float(fm[0]) if fm is not None else res["abaqus_mass"],
           "abaqus_mass": res["abaqus_mass"], "lambda1": res["lambda1"], "source": source,
           "status": "ok", "wall_time_s": res.get("wall_time_s", np.nan), "mesh_size": mesh}
    t = load_table(prob)
    if not len(t) or not (t["run_id"] == rid).any():
        pd.concat([t, pd.DataFrame([row])]).to_csv(table_path(prob), index=False)
    return row


def training_set(prob):
    """Successful runs on the training mesh -> (U in [0,1]^d, log lambda1, rows)."""
    t = load_table(prob)
    rows = t[np.isclose(t["mesh_size"], prob.abq["mesh_size"]) & (t["status"] == "ok")].reset_index(drop=True)
    return prob.to_unit(rows[prob.names].to_numpy(float)), np.log(rows["lambda1"].to_numpy(float)), rows
