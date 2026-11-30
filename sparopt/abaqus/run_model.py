# -*- coding: utf-8 -*-
"""Build or open the model, apply one design, run the buckling step, write results.json.

Runs INSIDE Abaqus (Python 2.7: no f-strings, no numpy), started by sparopt/runner.py:

    abaqus cae noGUI=run_model.py -- params.json

params.json = {"x": {name: value}, "abaqus": {...config...}, "model_params": {...}}

Model sources (abaqus.model in the YAML):
  .py / .jnl  executed as a script; every design variable (e.g. t_f), P (= model_params) and
              mesh_size are already defined as Python variables, so write t_f where the
              journal had the number.
  .cae        opened (the file itself is never saved over); then the abaqus.apply lines run,
              e.g.  "mdb.models['Model-1'].sections['Skin'].setValues(thickness=t_skin)"
Then: every part is re-seeded at mesh_size and meshed, the model's buckle step gets num_eigen
(and the Lanczos solver if asked), the job runs, and lambda_1 = first positive eigenvalue.
"""
from abaqus import *
from abaqusConstants import *
from caeModules import *
from odbAccess import openOdb
import json
import sys

PRM = json.load(open(sys.argv[-1]))
ABQ = PRM["abaqus"]
env = dict(globals())
env.update(PRM["x"])
env.update(P=PRM["model_params"], mesh_size=ABQ["mesh_size"])

if ABQ["model"].lower().endswith(".cae"):
    openMdb(pathName=str(ABQ["model"]))
else:
    Mdb()
    execfile(str(ABQ["model"]), env)
for line in ABQ.get("apply") or []:
    exec(line, env)

# the model with a buckle step
m, step = [(mm, s) for mm in mdb.models.values() for s in mm.steps.values()
           if type(s).__name__ == "BuckleStep"][0]

for p in m.parts.values():
    p.seedPart(size=ABQ["mesh_size"], deviationFactor=0.1, minSizeFactor=0.1)
    p.generateMesh()
step.setValues(numEigen=int(ABQ["num_eigen"]))
if str(ABQ.get("eigensolver", "")).lower() == "lanczos":
    # Lanczos with minEigen=0 returns positive modes only. Abaqus refuses it for some models
    # (e.g. distributing couplings, connector or hybrid elements); then keep the subspace solver.
    step.setValues(eigensolver=LANCZOS, minEigen=0.0)
m.rootAssembly.regenerate()
mass = float(m.rootAssembly.getMassProperties()["mass"])

n = int(ABQ.get("num_cpus", 1))
job = mdb.Job(name="job", model=m.name, numCpus=n, numDomains=n)
job.submit(consistencyChecking=OFF)
job.waitForCompletion()

eigs = []
try:
    odb = openOdb("job.odb", readOnly=True)
    for frame in odb.steps[step.name].frames:
        if "EigenValue" in frame.description:       # e.g. "Mode 1: EigenValue = 4.3526"
            eigs.append(float(frame.description.split("=")[-1]))
    odb.close()
except Exception:
    pass
positive = sorted(e for e in eigs if e > 0)
with open("results.json", "w") as f:
    json.dump({"eigenvalues": eigs, "lambda1": positive[0] if positive else None,
               "abaqus_mass": mass, "status": "ok" if positive else "no_positive_eigenvalue"}, f, indent=2)
