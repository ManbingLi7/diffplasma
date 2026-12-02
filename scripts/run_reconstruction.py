"""Equilibrium reconstruction with uncertainty quantification.

1. One reconstruction from noisy synthetic wall probes (+ internal constraint).
2. Diagnostic design study: how parameter uncertainties depend on the precision of an
   internal measurement (Fisher information from autodiff — no Monte Carlo needed).
3. Closure test: 300 noise realisations fitted in one vmapped call; check pulls ~ N(0,1),
   68 % coverage and χ² distribution.

Outputs: figures/reconstruction.png, figures/results_reconstruction.json
"""
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from diffplasma.equilibrium import make_grid, solve_equilibrium
from diffplasma.reconstruction import (closure_test, fit, forward, make_diagnostics,
                                       simulate_data, wall_field)

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
TRUTH = jnp.array([0.5, 2.0, 1.5])          # (β, α, γ)
THETA0 = jnp.array([0.35, 1.6, 1.15])       # deliberately wrong starting guess
NAMES = ["β", "α", "γ"]
res = {}

# ---------------------------------------------------------------- 1. single reconstruction
grid = make_grid(65, 65)
diag = make_diagnostics(grid, n_probes=32, n_internal=16, sigma_probe=1e-3, sigma_internal=5e-5)
data = simulate_data(grid, diag, TRUTH, jax.random.PRNGKey(42))
t = time.perf_counter()
th, cov, chi2 = jax.jit(lambda d: fit(grid, diag, d, THETA0))(data)
th.block_until_ready()
sig = jnp.sqrt(jnp.diag(cov))
corr = cov / sig[:, None] / sig[None, :]
res["single_fit"] = {"truth": TRUTH.tolist(), "fit": th.tolist(), "sigma": sig.tolist(),
                     "chi2": float(chi2), "ndf": int(data.size - 3),
                     "correlation": np.asarray(corr).round(4).tolist(),
                     "wall_time_s_incl_compile": time.perf_counter() - t}
print("fit:", res["single_fit"])

# ---------------------------------------------------------------- 2. design study
sig_int = np.logspace(-6, -3, 13)
design = []
J_mag = jax.jacfwd(lambda x: forward(grid, make_diagnostics(grid, 32, 0), x))(TRUTH)
s_mag = jnp.sqrt(jnp.diag(jnp.linalg.inv(J_mag.T @ J_mag)))
for s in sig_int:
    d = make_diagnostics(grid, 32, 16, sigma_internal=float(s))
    J = jax.jacfwd(lambda x: forward(grid, d, x))(TRUTH)
    design.append(np.sqrt(np.diag(np.linalg.inv(np.asarray(J.T @ J)))))
design = np.array(design)
# Fisher eigen-analysis (magnetics only): which parameter combinations are measured?
F = np.asarray(J_mag.T @ J_mag)
evals, evecs = np.linalg.eigh(F)
res["design"] = {"sigma_internal": sig_int.tolist(), "sigma_params": design.tolist(),
                 "sigma_params_magnetics_only": s_mag.tolist(),
                 "fisher_eigvals_magnetics_only": evals.tolist(),
                 "fisher_weakest_direction": evecs[:, 0].tolist()}

# ---------------------------------------------------------------- 3. closure test
grid_c = make_grid(41, 41)
diag_c = make_diagnostics(grid_c, 32, 16, sigma_probe=1e-3, sigma_internal=5e-5)
t = time.perf_counter()
ths, sigs, chi2s = closure_test(grid_c, diag_c, TRUTH, THETA0, n_toys=300, seed=1)
ths.block_until_ready()
pulls = np.asarray((ths - TRUTH) / sigs)
ndf = 32 + 16 - 3
res["closure"] = {"n_toys": 300, "wall_time_s": time.perf_counter() - t,
                  "pull_mean": pulls.mean(0).tolist(), "pull_std": pulls.std(0).tolist(),
                  "coverage_68": (np.abs(pulls) < 1).mean(0).tolist(),
                  "chi2_mean_over_ndf": float(np.mean(chi2s) / ndf)}
print("closure:", res["closure"])

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
psi = solve_equilibrium(grid, TRUTH)
bw = wall_field(grid, psi)
idx = np.asarray(diag.probe_idx)
meas = np.asarray(data[:32]) * diag.sigma_probe
best = np.asarray(forward(grid, diag, th)[:32]) * diag.sigma_probe
ax[0].plot(np.arange(bw.size), bw, "k-", lw=1, label="true wall field")
ax[0].errorbar(idx, meas, yerr=diag.sigma_probe, fmt="o", ms=3, label="noisy probes")
ax[0].plot(idx, best, "C3x", label="reconstruction")
ax[0].set(title=f"(a) Wall probes: χ²/ndf = {float(chi2)/(data.size-3):.2f}",
          xlabel="position along wall (ccw)", ylabel="B_pol [T]")
ax[0].legend(fontsize=8)

for k in range(3):
    ax[1].loglog(sig_int, design[:, k] / TRUTH[k], "o-", ms=3, label=f"{NAMES[k]}")
    ax[1].axhline(float(s_mag[k] / TRUTH[k]), color=f"C{k}", ls=":", lw=1)
ax[1].set(title="(b) Design study: value of an internal diagnostic",
          xlabel="internal measurement noise σ_int [Wb/rad]",
          ylabel="relative 1σ uncertainty")
ax[1].text(0.03, 0.92, "dotted: magnetics only", transform=ax[1].transAxes, fontsize=8)
ax[1].legend(fontsize=8)

xs = np.linspace(-4, 4, 200)
for k in range(3):
    ax[2].hist(pulls[:, k], bins=24, range=(-4, 4), histtype="step", lw=1.5, density=True,
               label=f"{NAMES[k]}: μ={pulls[:,k].mean():+.2f}, σ={pulls[:,k].std():.2f}")
ax[2].plot(xs, stats.norm.pdf(xs), "k--", lw=1, label="N(0,1)")
ax[2].set(title="(c) Closure test: pulls over 300 toys", xlabel="(θ̂ − θ_true)/σ̂")
ax[2].legend(fontsize=8)

ax[3].hist(np.asarray(chi2s), bins=25, density=True, histtype="step", lw=1.5, label="toys")
xc = np.linspace(10, 90, 200)
ax[3].plot(xc, stats.chi2.pdf(xc, ndf), "k--", lw=1, label=f"χ² pdf, ndf={ndf}")
ax[3].set(title="(d) Goodness of fit across toys", xlabel="χ² at optimum")
ax[3].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "reconstruction.png", dpi=140)
(FIG / "results_reconstruction.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: v for k, v in res.items() if k != "design"}, indent=2))
