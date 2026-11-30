# spar-opt

**Minimum-mass design of buckling-critical structures, using a Gaussian-process surrogate and Abaqus.**

You give it an Abaqus model, the design variables and a buckling requirement (λ₁ ≥ λ_req). It finds the lightest design that meets the requirement while running as few finite-element analyses as it can. Every reported answer is an FEA result on a fine verification mesh, never a surrogate prediction.

Developed by **Zachary Candau**, Megha Kannan and Noelle Blair (SE 285, UC San Diego, 2026).

![Search through the design space](docs/search.png)

## Result: wing spar
The example is the main spar of a light aircraft wing (Cessna 177B-like):
- a 4.8 m filleted I-beam, 7075-T6 flanges and a 2024-T3 web
- clamped at the root and braced by six ribs
- loaded by an elliptic +2.5 g lift (12.4 kN)

The design variables are the flange and web thickness. The requirement is a 1.5 safety factor on buckling.

| | t_f / t_w [mm] | mass [kg] | λ₁ |
|---|---|---|---|
| original design | 5.0 / 4.0 | 13.91 | 3.19 |
| lightest of the 10 starting designs with λ₁ ≥ 1.5 | 3.5 / 2.4 | 9.54 | 1.97 |
| **optimized (verified on the 0.005 m mesh)** | **3.57 / 1.01** | **7.80** | **1.538** |

That is **44 % lighter** than the original design and **18 % lighter** than the best starting design. It took **26 Abaqus runs in about 1 hour** on one desktop PC, 10 of them the given starting designs. A topology optimization of the same spar is estimated at **5–29 h**, and at the license's node limit it could not even resolve the 1 mm web ([notebooks/02_compute.ipynb](notebooks/02_compute.ipynb)).

## How it works
1. **Surrogate.** A Gaussian process, written from scratch in numpy, models log λ₁ over the scaled design variables. It uses a Matérn 5/2 kernel with one length scale per variable, fitted by maximum likelihood, and is checked by closed-form leave-one-out.
2. **Where to run next: constrained expected improvement.** Each candidate is scored by its expected mass saving × P(λ₁ ≥ λ_req), where the probability comes from the GP's posterior mean and uncertainty. The best candidate is run in Abaqus, the GP is refit, and the loop repeats.
3. **Two meshes.** Fine meshes are slow, so the GP learns from a cheap *training* mesh. A coarse mesh over-predicts λ, so on the training mesh the GP must reach a margin B·λ_req (the *boundary layer*). The best design is then re-run on the *verify* mesh, and its λ must land in [λ_req, T·λ_req] (the *target layer*). If it doesn't, B is recalibrated from the measured mesh error and another round runs.
4. **Mass** comes from a formula in the config. If there isn't one, a second GP learns it from the mass Abaqus reports.

Supports 1–6 design variables. Candidates are a quasi-random (Sobol) sample, and the best few are refined with L-BFGS-B.

## Install
Requires Python ≥ 3.9 and Abaqus (tested with Abaqus 2022; the Abaqus side runs in its built-in Python 2.7).
```
git clone https://github.com/ZCandont/spar-opt.git
cd spar-opt
pip install -e ".[dev]"
python -m pytest            # GP vs scikit-learn, optimizer on 2- and 4-variable test problems (no Abaqus needed)
```

## Run the spar example
Set `abaqus.command` in [examples/spar/spar.yaml](examples/spar/spar.yaml) to your Abaqus command (e.g. `C:/SIMULIA/Commands/abq2022.bat`), then:
```
python -m sparopt run    examples/spar/spar.yaml --dry-run          # fit the GP to the saved runs, show the next design (no Abaqus)
python -m sparopt run    examples/spar/spar.yaml                    # optimize: rounds of (search -> verify -> recalibrate B)
python -m sparopt verify examples/spar/spar.yaml                    # re-run the current best design on the verify mesh
python -m sparopt eval   examples/spar/spar.yaml t_f=0.005 t_w=0.004   # one Abaqus run
```
Every run gets a folder `runs/<run_id>/` (params, Abaqus files, `results.json`) and a row in `results.csv`, the table the GP learns from. Runs already done are never repeated, so an interrupted optimization picks up where it stopped.

## Use it on your own part
Copy `examples/spar/` and edit the YAML:
- **`variables`**: names and bounds, in SI units.
- **`lambda_required`**: the buckling factor to reach.
- **`mass_formula`**: a numpy expression of the variables, e.g. `"7850*0.5*(t1 + t2)"`. If you leave the line out you'll be asked for one; set it to `null` to learn mass with a GP.
- **`abaqus.model`**: your model, either a script or a `.cae`.
  - A **`.jnl` or `.py` script** (the journal Abaqus/CAE writes as you build a model). Replace the numbers you want to optimize with the variable names (`t_f` instead of `0.005`); those names, plus `P` (your `model_params`) and `mesh_size`, are already defined when the script runs. [examples/spar/build_spar.py](examples/spar/build_spar.py) is a cleaned-up journal of this kind.
  - A **`.cae`**, plus `apply` lines that set the variables, e.g. `"mdb.models['Model-1'].sections['Skin'].setValues(thickness=t_skin)"`. Works directly for shell thicknesses and other properties that don't change the geometry. The `.cae` file itself is never overwritten.
- The model needs a **Buckle step** with the load applied in it. The tool sets the number of modes, re-meshes every part at `mesh_size` (training) or `verify_mesh`, runs the job, and takes λ₁ as the first positive eigenvalue.

Tips:
- Run a short mesh study first; it tells you the training/verify ratio and a good starting B (start at 1.2 if unsure).
- `eigensolver: lanczos` asks Abaqus for positive modes only, but Abaqus refuses it for models with distributing couplings, connector or hybrid elements.
- Multi-core jobs (`num_cpus`) need parallel license seats.

## Repository
```
sparopt/            the optimizer (Python 3): gp.py, optimizer.py, runner.py, problem.py, CLI in __main__.py
sparopt/abaqus/     run_model.py, the generic Abaqus-side runner (Python 2.7)
examples/spar/      spar.yaml, build_spar.py, results.csv (all 30 Abaqus runs of the study)
notebooks/          01_results (GP check, search path, convergence, mesh check), 02_compute (vs topology optimization)
tests/              test_gp.py, test_optimizer.py
```

## Limitations
- **Buckling only.** Linear eigenvalue buckling, with no imperfections and no plasticity. At 2.5 g the optimized spar's root bending stress (~1.3 GPa) exceeds 7075-T6 yield. Strength is left to material selection and is not a constraint here.
- Linear buckling is non-conservative; a nonlinear (Riks) check of the final design is a good next step.
- The free-meshed cross-section causes about 1 % scatter in λ on the verify mesh (a 0.001 % change in t_f moved λ by 0.9 %). That is a third of the 3 % target layer.
- Each proposal is evaluated one at a time; batch proposals could use several license seats in parallel.

## License
MIT. See [LICENSE](LICENSE).
