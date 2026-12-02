 # diffplasma

**Differentiable plasma equilibrium and transport solvers in JAX**: verified numerics, gradient-based reconstruction with calibrated uncertainties, and a learned transport closure (universal differential equation).

This is a compact research prototype. It covers the full loop *numerical solver → verification → calibration against data → uncertainty → **what happens when the model doesn't match reality** → hybrid physics/ML model*. All data are **synthetic**, so every result can be checked against a known ground truth.

| | What | Key numbers |
|---|---|---|
| 1 | Nonlinear Grad–Shafranov equilibrium solver, differentiable end to end | MMS order **2.00**; residual **5e-13**; autodiff vs finite-difference agreement **5e-10**; **~20 ms** per nonlinear solve (65×65, CPU) |
| 2 | Equilibrium reconstruction from wall magnetic probes (+ internal constraint) | 300-toy closure test: pull widths **0.96–1.01**, ⟨χ²⟩/ndf **1.006** |
| 3 | **Sim-to-real:** reconstruction when the "real" data contain calibration errors or missing physics | Naive fit is off by **12σ** (0 % coverage) with missing physics; expanded physics + GP discrepancy restores coverage to **79–90 %** with bias **≤ 0.14σ**; residual autocorrelation tells the two failure types apart (**−0.05** vs **+0.50**) |
| 4 | Stiff 1-D heat transport (implicit Diffrax) with a neural closure χ(∇T/T) | Fits training data where a constant-χ model fails (χ²/N **1.5** vs **89**); out-of-distribution error **21 %** at 2× and **65 %** at 4× training power (baseline: 120 % / 243 %) |

---

## 1. Differentiable Grad–Shafranov solver — `diffplasma/equilibrium.py`

Solves Δ\*ψ = −μ₀ R j_φ(R, ψ) on a fixed (rectangular) boundary, with a Jeon-type current profile
j_φ ∝ [β R/R₀ + (1−β) R₀/R](1 − ψ_N^α)^γ normalised to the plasma current I_p.

Numerical choices:
* **Conservative second-order finite differences.** The scheme reproduces the polynomial Solov'ev solution to machine precision (this is a test).
* **Fast direct solver by matrix diagonalisation.** The operator is separable, A = D_R ⊗ I + I ⊗ D_Z. D_R is not symmetric, but the similarity transform diag(R)^½ makes it symmetric, so both 1-D operators get *real* eigendecompositions (`eigh`) computed once. Every solve is then four dense matmuls and a division: no iteration, GPU-friendly, and trivially differentiable.
* **Picard iteration** with under-relaxation and an I_p constraint, inside `lax.fori_loop`, so it is jit-compiled and differentiable in forward and reverse mode. The magnetic-axis flux uses a sub-grid parabolic estimate instead of the raw grid maximum.

![equilibrium](figures/equilibrium.png)

**Verification** (`scripts/run_equilibrium.py`):
* (b) Method of manufactured solutions ψ = R² sin 3R cos 2Z, with the source term computed *by autodiff*: observed order 1.999, 2.000, 2.000.
* (b) Nonlinear self-convergence of ∫ψ dA: the order rises 0.96 → 1.59 → 1.79 up to 257². It is pre-asymptotic because j_φ ∝ (1−ψ_N^α)^γ with γ = 1.5 is not smooth at the wall. With γ = 3 (a smoother edge) the observed order is 1.7–2.2.
* (c) Picard reaches a relative PDE residual of 5e-13 in about 65 iterations.
* (d) Forward-mode autodiff gradients agree with central finite differences to 5e-10. Forward and reverse mode agree to 1e-10 (tested).

## 2. Equilibrium reconstruction with UQ — `diffplasma/reconstruction.py`

*Forward model:* θ = (β, α, γ) → ψ → 32 wall probes of the poloidal field (σ = 1 mT), optionally plus 16 internal flux samples on the midplane (a stand-in for internal diagnostics such as MSE).
*Inverse problem:* Levenberg–Marquardt on whitened residuals. The Jacobian ∂d/∂θ comes from **forward-mode autodiff through the nonlinear solver**. *Uncertainty:* Laplace/Fisher covariance (Jᵀ Σ⁻¹ J)⁻¹.

![reconstruction](figures/reconstruction.png)

* (a) A single reconstruction from a deliberately wrong starting point: χ²/ndf = 0.94. Fit: β = 0.499 ± 0.005, α = 1.91 ± 0.09, γ = 1.44 ± 0.06 (truth 0.5, 2.0, 1.5).
* **Identifiability.** With magnetics only, β (the in/out current asymmetry, which drives the Shafranov-like shift) is measured to 2 %. α and γ are 99 % correlated: the Fisher matrix has a near-null direction ≈ (0, 0.84, 0.54), meaning external probes see only one "peakedness" combination of the profile. This mirrors the well-known limits of magnetics-only reconstruction.
* (b) **Design study.** Parameter uncertainty as a function of the internal diagnostic's noise level, computed directly from autodiff Fisher information with no Monte Carlo. It shows how good an internal measurement must be before it pays off.
* (c, d) **Closure test.** 300 independent noise realisations fitted in *one* `jit(vmap(...))` call. Pulls are ≈ N(0, 1) (means ≤ 0.06, widths 0.96–1.01). 68 % coverage is 67–74 %, consistent within the ±2.7 % statistical precision of 300 toys. χ² follows the expected χ²(45) distribution. The uncertainties are therefore calibrated, not just reported.

## 3. Sim-to-real: when the model does not match reality — `diffplasma/simtoreal.py`

The closure test above fits data generated by the *same* model, and real machines never give you that. So here the "real" data are generated with controlled mismatches, and the question is whether the reported uncertainties are still honest.

| Scenario | How "reality" differs from the model |
|---|---|
| S0 matched | (control) |
| S1 calibration error | every magnetic probe has an unknown gain error, 3 % r.m.s. |
| S2 missing physics | the plasma carries an extra edge-localised current (15 % of I_p, pedestal/bootstrap-like) that the model does not contain |

In S2 the truth is not in the model family, so "the true θ" does not exist. Every method is therefore judged on **physical quantities of interest** defined for any equilibrium: the current centroid R_c and the axis flux ψ_axis. Their uncertainties are propagated from Cov(θ) with autodiff (delta method). There are 150 toy shots per scenario, so coverage has a statistical precision of about ±4 %.

Methods compared (all generalised least squares with a data covariance C):
* **naive:** C = I, trusting the model completely.
* **scale:** PDG-style scale factor, Cov × max(1, χ²/ndf).
* **nuisance:** probe gain errors marginalised analytically, C = I + diag(σ_g² d²).
* **discrepancy:** Kennedy–O'Hagan-style Gaussian-process model discrepancy, C = I + τ²K, smooth along the wall and in R. τ² is estimated per shot by a method of moments on the projected residuals.
* **expanded:** add the suspected missing physics, a free edge-current fraction f, with a deliberately **wrong** shape (ψ_c = 0.80, w = 0.08 instead of 0.85, 0.06), because in reality the exact shape is unknown too.
* **expanded+disc:** the expanded physics model plus the GP discrepancy for its remaining shape error.

![sim-to-real](figures/sim_to_real.png)

What the study shows:
* **(a) Diagnose before you fix.** The naive-fit residuals look different for the two failure types. Calibration errors leave *white* residuals (lag-1 autocorrelation −0.05 ± 0.21 over 20 shots). Missing physics leaves a *coherent* pattern along the wall (+0.50 ± 0.11). The residual structure tells you which fix to use.
* **(b, c) Calibration errors (S1):** the naive fit undercovers R_c (31 %, χ²/ndf = 6.5). Marginalising the gain errors restores coverage (67 %) and χ²/ndf = 1.0.
* **(b, c) Missing physics (S2):** the naive fit is **confidently wrong**: R_c is biased by +12σ with 0 % coverage. Purely statistical patches do not fix this. The scale factor and the gain marginalisation leave R_c at 0 % coverage, and the GP discrepancy alone repairs ψ_axis but leaves R_c biased by 2.6σ. Adding physics alone (expanded) recovers the edge fraction well (f̂ = 0.145 vs 0.15), but the wrong assumed shape still biases the QoIs (9–37 % coverage). Only **expanded physics + discrepancy** gives honest answers: bias −0.05σ / +0.14σ, coverage 79 % / 90 % (slightly conservative), χ²/ndf = 1.06.
* **Each fix is specific to one failure type.** The method that fixes S2 does not fix S1 (49 % coverage on R_c), and the reverse is also true. A single "uncertainty inflation" knob is not enough.
* **(d)** A single shot can look fine while the ensemble is miscalibrated. In this shot the expanded model lands close to the truth, yet across 150 shots it covers only 9 %. Calibration can only be judged on an ensemble.

**Takeaway.** In these tests model error, not noise, dominated what went wrong. The workflow that worked: verify the solver, check the residual structure, model the identified mismatch (physics first, then a statistical discrepancy for what is left), and confirm coverage on an ensemble.

## 4. Stiff transport with a learned closure — `diffplasma/transport.py`

∂T/∂t = (1/ρ) ∂_ρ(ρ χ ∂_ρ T) + S(ρ), with χ depending on the normalised gradient g = −T′/T.
The ground truth is a smooth **critical-gradient** model (χ rises steeply above g_c, as in stiff turbulent transport). The finite-volume discretisation is integrated with the implicit adaptive ESDIRK solver `Kvaerno5` from **Diffrax**: the diffusion operator is stiff.

**UDE.** χ(g) = χ₀ + softplus(MLP(g)) (Equinox). The network is trained by back-propagating through the implicit solver on noisy (3 %) profile data from two heating powers. Its input is the physical gradient, so it learns a *closure law*, not a profile. The baseline is a single constant χ fitted the same way.

![transport](figures/transport_ude.png)

* (a) The neural closure reaches χ²/N = 1.5 on the training data, near the 3 % noise level. The best constant χ is stuck at 89: no single diffusivity can produce stiff, gradient-clamped profiles.
* (b) **The closure law is recovered where the data constrain it.** Inside the grey band (normalised gradients actually present in the training profiles), the learned χ(g) follows the true critical-gradient curve, including the threshold near g_c = 2.5. Outside the band, nothing in the data tells the network how χ continues, and it flattens.
* (c, d) **Out-of-distribution test at higher heating power.** That flattening directly sets the extrapolation error. At 2× the highest training power the steady-state profile is off by at most 21 %; at 4×, by 65 %, because the plasma moves into gradients the model never saw. The constant-χ baseline is off by 120 % and 243 %.

**Takeaway.** A learned closure is only trustworthy where its inputs were seen in training. Here that can be checked directly in physical variables, through the support of g. Next steps: (i) train across more operating points, (ii) add structure that encodes known physics, such as monotonicity of χ in g, and (iii) attach uncertainty (ensembles or a Laplace approximation on the network) that grows outside the training support, so a controller knows when not to trust the model.

---

## Fine-tuning a PDE foundation model — `poseidon/`

The `poseidon/` folder fine-tunes [Poseidon](https://github.com/camlab-ethz/poseidon) (CAMLab, ETH Zurich) on Grad–Shafranov equilibria generated with this solver, compares it with training from scratch, and tests both on unseen physics (an edge current absent from training). Step-by-step instructions for a Slurm GPU cluster are in [`poseidon/README.md`](poseidon/README.md).

## Run it

```bash
pip install -e ".[dev]"
pytest -q                               # 16 tests, ~1 min on CPU
python scripts/run_equilibrium.py       # → figures/equilibrium.png
python scripts/run_reconstruction.py    # → figures/reconstruction.png (closure test ≈ 4 min CPU)
python scripts/run_sim_to_real.py       # → figures/sim_to_real.png    (3 × 150 toys ≈ 12 min CPU)
python scripts/run_transport_ude.py     # → figures/transport_ude.png  (≈ 10–20 min CPU)
```
Numbers in this README come from `figures/results_*.json`, which the scripts write.

## Tests — `tests/`
Exactness on the Solov'ev solution · second-order MMS convergence · nonlinear PDE residual and I_p constraint · autodiff vs finite differences (forward and reverse) · linear scaling ψ ∝ I_p · noise-free reconstruction recovers the truth · internal diagnostics reduce the uncertainty · sim-to-real: zero edge current reproduces the base model, edge current conserves I_p, the discrepancy kernel gives a well-conditioned covariance, the τ² moment estimator is unbiased (4000 draws), and the expanded model recovers the edge fraction · steady-state power balance (edge heat flux = injected power) · monotone positive profiles · finite non-zero gradients through the implicit solver. CI: GitHub Actions.

## Limitations, and what I would do next
This is a two-week-scale prototype, so the simplifications are deliberate:
* **Fixed rectangular boundary.** Next: free-boundary equilibrium with coil and vessel Green's functions and a realistic (e.g. TCV) geometry, with sparse or iterative linear solvers (Lineax) for non-separable domains.
* **Picard plus unrolled differentiation.** Next: Newton–Krylov with implicit differentiation (Optimistix), so gradient cost is independent of iteration count.
* **Synthetic diagnostics and controlled mismatches.** Next: realistic magnetic probe and flux-loop geometry, more failure types (probe misalignment, eddy currents, boundary-shape error), learning the discrepancy kernel's hyperparameters from many shots, and validation on experimental data.
* **1-D transport with a single scalar closure.** Next: couple to the equilibrium (geometry factors), multiple channels, and benchmarks against established codes (e.g. TORAX for transport, FreeGS for equilibrium).

## Author
Manbing Li. Physicist (PhD, AMS-02 group, CERN); Research Associate, University of Geneva / DAMPE. Background in precision measurement, likelihood fitting and systematic-uncertainty budgets, and ML for particle identification.
Developed with AI coding assistance (Claude Code). All numerical claims are covered by tests or produced by the scripts above.
