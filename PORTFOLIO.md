# Surrogate-based buckling optimization of a wing spar

*Zachary Candau, with Megha Kannan and Noelle Blair. SE 285, UC San Diego, 2026.*
*Code: [github.com/ZCandont/spar-opt](https://github.com/ZCandont/spar-opt)*

**The problem.** A wing spar has to be as light as possible without buckling. Each buckling analysis in Abaqus takes minutes, so searching the design space by brute force costs days of compute.

**The approach.** I wrote a Gaussian-process surrogate from scratch in numpy. It learns the buckling load factor λ₁ from a handful of Abaqus runs. Then a constrained expected-improvement criterion picks the single most useful next analysis: the design with the largest expected mass saving, weighted by the probability that it is still safe. A two-mesh scheme lets the surrogate learn on a cheap mesh, while every answer is confirmed on a fine one. A safety margin on the cheap mesh is recalibrated automatically from the measured mesh error until the verified design lands just above the requirement.

**The result.** The spar is a 4.8 m aluminium I-beam under a +2.5 g elliptic lift, with a 1.5 safety factor on buckling. The optimizer found a design **44 % lighter** than the original (7.80 kg vs 13.91 kg), using **26 Abaqus runs in about one hour** on a desktop PC. An equivalent topology optimization is estimated at 5–29 hours.

![Search path](docs/search.png)

**What it became.** The project is now a small, general tool. You point it at any Abaqus model (a journal script or a `.cae`), name up to six design variables in a YAML file, and it runs the same loop.

**Skills.** Gaussian processes and Bayesian optimization (from scratch, validated against scikit-learn), finite-element buckling analysis and mesh convergence, Abaqus Python scripting and automation, numerical linear algebra (Cholesky solves, closed-form leave-one-out, eigensolver selection).
