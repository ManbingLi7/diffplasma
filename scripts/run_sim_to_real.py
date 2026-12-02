"""Sim-to-real study: are reconstruction uncertainties still honest when the model is wrong?

Three scenarios (matched / probe calibration errors / missing edge current) × six methods,
150 toy shots each, judged on physical quantities of interest (current centroid R_c and
axis flux ψ_axis). Plus a residual diagnostic that tells the two kinds of mismatch apart.

Outputs: figures/sim_to_real.png, figures/results_sim_to_real.json
"""
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from diffplasma.equilibrium import make_grid, solve_equilibrium
from diffplasma.reconstruction import make_diagnostics
from diffplasma.simtoreal import (GAIN_SIGMA, IP, METHODS, coverage_study, gls_fit,
                                  measure, truth)

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
TRUTH = jnp.array([0.5, 2.0, 1.5])
THETA0 = jnp.array([0.4, 1.7, 1.2])
N_TOYS = 150
SCEN = {"S0": "matched", "S1": "probe gain errors", "S2": "missing edge current"}
QOI = ["R_c", "ψ_axis"]

grid = make_grid(41, 41)
diag = make_diagnostics(grid, 32, 16, sigma_internal=5e-5)
results, res_json = {}, {"n_toys": N_TOYS, "scenarios": {}}

t0 = time.time()
for k, sc in enumerate(SCEN):
    r = coverage_study(grid, diag, TRUTH, THETA0, sc, n_toys=N_TOYS, seed=10 + k)
    results[sc] = r
    res_json["scenarios"][sc] = {
        "description": SCEN[sc], "q_true": r["q_true"].tolist(),
        "edge_fraction_fit_mean": float(r["f_fit"].mean()),
        "methods": {m: {"pull_mean": r["pulls"][:, i].mean(0).tolist(),
                        "pull_std": r["pulls"][:, i].std(0).tolist(),
                        "coverage_68": (np.abs(r["pulls"][:, i]) < 1).mean(0).tolist(),
                        "chi2_ndf_mean": float(r["chi2ndf"][:, i].mean()),
                        "mean_sigma": r["widths"][:, i].mean(0).tolist()}
                    for i, m in enumerate(METHODS)}}
    print(f"{sc} done after {time.time()-t0:.0f}s", flush=True)
res_json["wall_time_s"] = time.time() - t0

# ---------------------------------------------------------------- residual diagnosis
model = lambda th: measure(grid, diag, solve_equilibrium(grid, th, IP))
fit = jax.jit(lambda d: gls_fit(model, d, THETA0, jnp.eye(d.size), n_steps=25))
n_p = diag.probe_idx.size


def residuals(sc, key):
    clean, _ = truth(grid, diag, TRUTH, sc)
    kn, kg = jax.random.split(key)
    d = clean
    if sc == "S1":
        d = d.at[:n_p].multiply(1 + GAIN_SIGMA * jax.random.normal(kg, (n_p,)))
    d = d + jax.random.normal(kn, d.shape)
    return np.asarray(fit(d)[4][:n_p])           # whitened probe residuals


def lag1(x):
    x = x - x.mean()
    return float(np.sum(x * np.roll(x, 1)) / np.sum(x * x))   # periodic along the wall


diagn = {}
for sc in SCEN:
    rs = [residuals(sc, jax.random.PRNGKey(100 + i)) for i in range(20)]
    diagn[sc] = {"example": rs[0], "lag1": [lag1(r) for r in rs]}
res_json["residual_lag1_autocorr"] = {sc: {"mean": float(np.mean(v["lag1"])),
                                           "std": float(np.std(v["lag1"]))} for sc, v in diagn.items()}

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 4, figsize=(21, 4.8), gridspec_kw={"width_ratios": [1.2, 1.1, 1.1, 1.0]})

x = np.arange(n_p)
for sc, c in (("S1", "C1"), ("S2", "C3")):
    ax[0].plot(x, diagn[sc]["example"], "o-", ms=3, lw=1, color=c,
               label=f"{SCEN[sc]}: lag-1 autocorr {np.mean(diagn[sc]['lag1']):+.2f}")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set(title="(a) Diagnose first: naive-fit residuals along the wall",
          xlabel="probe index (ccw)", ylabel="residual / σ")
ax[0].legend(fontsize=8, loc="upper left")
ax[0].text(0.02, 0.04, "white residuals → calibration-type error\ncoherent residuals → missing physics",
           transform=ax[0].transAxes, fontsize=8)

cols = [f"{sc}\n{q}" for sc in SCEN for q in QOI]
cov = np.array([[res_json["scenarios"][sc]["methods"][m]["coverage_68"][qi]
                 for sc in SCEN for qi in range(2)] for m in METHODS])
bias = np.array([[res_json["scenarios"][sc]["methods"][m]["pull_mean"][qi]
                  for sc in SCEN for qi in range(2)] for m in METHODS])

im = ax[1].imshow(np.abs(cov - 0.68), cmap="RdYlGn_r", vmin=0, vmax=0.68, aspect="auto")
for i in range(cov.shape[0]):
    for j in range(cov.shape[1]):
        ax[1].text(j, i, f"{100*cov[i,j]:.0f}%", ha="center", va="center", fontsize=8)
ax[1].set_xticks(range(len(cols)), cols, fontsize=8)
ax[1].set_yticks(range(len(METHODS)), METHODS)
ax[1].set_title("(b) 68% interval coverage (target 68%, ±4% stat.)")

im2 = ax[2].imshow(np.minimum(np.abs(bias), 5), cmap="RdYlGn_r", vmin=0, vmax=5, aspect="auto")
for i in range(bias.shape[0]):
    for j in range(bias.shape[1]):
        ax[2].text(j, i, f"{bias[i,j]:+.1f}", ha="center", va="center", fontsize=8)
ax[2].set_xticks(range(len(cols)), cols, fontsize=8)
ax[2].set_yticks(range(len(METHODS)), METHODS)
ax[2].set_title("(c) Bias: mean pull (target 0)")

r2 = results["S2"]
qt = r2["q_true"][0]
est = qt + r2["pulls"][0, :, 0] * r2["widths"][0, :, 0]
err = r2["widths"][0, :, 0]
yy = np.arange(len(METHODS))[::-1]
ax[3].errorbar(1e3 * (est - qt), yy, xerr=1e3 * err, fmt="o", capsize=3)
ax[3].axvline(0, color="k", lw=1, label="truth")
ax[3].set_yticks(yy, METHODS)
ax[3].set(title="(d) One 'missing physics' shot: R_c estimate ± 1σ",
          xlabel="R_c − R_c,true [mm]")
ax[3].legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG / "sim_to_real.png", dpi=140)
(FIG / "results_sim_to_real.json").write_text(json.dumps(res_json, indent=2))
print(json.dumps({sc: {m: [round(v, 2) for v in res_json["scenarios"][sc]["methods"][m]["coverage_68"]]
                       for m in METHODS} for sc in SCEN}, indent=1))
print("lag1:", res_json["residual_lag1_autocorr"])
