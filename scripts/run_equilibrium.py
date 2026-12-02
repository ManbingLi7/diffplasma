"""Verification and showcase of the differentiable Grad–Shafranov solver.

1. Method of manufactured solutions: observed order of accuracy of the linear solver.
2. Nonlinear solve: Picard residual history and grid self-convergence of ψ_axis.
3. Gradient check: autodiff dψ_axis/dθ vs central finite differences.
4. Timing (jit-compiled, CPU) and the equilibrium itself.

Outputs: figures/equilibrium.png, figures/results_equilibrium.json
"""
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from diffplasma.equilibrium import (MU0, current_density, gs_residual, magnetic_axis,
                                    make_grid, solve_equilibrium, solve_linear)

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
THETA = jnp.array([0.5, 2.0, 1.5])
IP = 2.0e5
res = {}


# ---------------------------------------------------------------- 1. manufactured solution
def psi_m(R, Z):
    return jnp.sin(3 * R) * jnp.cos(2 * Z) * R**2


def gs_op(f):
    def op(R, Z):
        dR = jax.grad(f, 0)
        return R * jax.grad(lambda r, z: dR(r, z) / r, 0)(R, Z) + jax.grad(jax.grad(f, 1), 1)(R, Z)
    return jnp.vectorize(op)


ns, errs = [17, 33, 65, 129], []
for n in ns:
    g = make_grid(n, n)
    psi = solve_linear(g, gs_op(psi_m)(g.RR, g.ZZ), psi_m(g.RR, g.ZZ))
    errs.append(float(jnp.max(jnp.abs(psi - psi_m(g.RR, g.ZZ)))))
orders = [float(jnp.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]
res["mms"] = {"n": ns, "max_err": errs, "observed_order": orders}
print("MMS orders:", orders)

# ---------------------------------------------------------------- 2. nonlinear convergence
grid = make_grid(65, 65)
iters = list(range(5, 101, 5))
resid = [float(gs_residual(grid, solve_equilibrium(grid, THETA, IP, n_iter=k), THETA, IP)) for k in iters]
res["picard"] = {"iterations": iters, "rel_residual": resid}

ns_nl = [17, 33, 65, 129, 257]
def flux_integral(n):
    g = make_grid(n, n)
    return float(solve_equilibrium(g, THETA, IP).sum() * g.dA)   # ∫ψ dA (ψ=0 on wall → trapezoid rule)


psi_ax = [flux_integral(n) for n in ns_nl]
diffs = [abs(psi_ax[i + 1] - psi_ax[i]) for i in range(len(psi_ax) - 1)]
res["self_convergence"] = {"n": ns_nl, "flux_integral": psi_ax,
                           "observed_order": [float(jnp.log2(diffs[i] / diffs[i + 1])) for i in range(len(diffs) - 1)]}
print("self-convergence orders:", res["self_convergence"]["observed_order"])

# ---------------------------------------------------------------- 3. gradient check
f = jax.jit(lambda th: solve_equilibrium(grid, th, IP).max())
g_ad = jax.jacfwd(f)(THETA)
eps = 1e-5
g_fd = jnp.array([(f(THETA.at[i].add(eps)) - f(THETA.at[i].add(-eps))) / (2 * eps) for i in range(3)])
res["gradient_check"] = {"autodiff": g_ad.tolist(), "finite_diff": g_fd.tolist(),
                         "max_rel_diff": float(jnp.max(jnp.abs(g_ad - g_fd) / jnp.abs(g_fd)))}
print("grad check rel diff:", res["gradient_check"]["max_rel_diff"])

# ---------------------------------------------------------------- 4. timing
solve = jax.jit(lambda th: solve_equilibrium(grid, th, IP))
solve(THETA).block_until_ready()
t = time.perf_counter()
for k in range(20):
    solve(THETA + 1e-3 * k).block_until_ready()
res["timing_ms_per_nonlinear_solve_65x65_cpu"] = 1e3 * (time.perf_counter() - t) / 20
batch = jax.jit(jax.vmap(lambda th: solve_equilibrium(grid, th, IP)))
thetas = THETA + 0.01 * jax.random.normal(jax.random.PRNGKey(0), (64, 3))
batch(thetas).block_until_ready()
t = time.perf_counter(); batch(thetas).block_until_ready()
res["timing_ms_per_solve_vmap64_cpu"] = 1e3 * (time.perf_counter() - t) / 64
print("timing:", res["timing_ms_per_nonlinear_solve_65x65_cpu"], res["timing_ms_per_solve_vmap64_cpu"])

# ---------------------------------------------------------------- figure
psi = solve(THETA)
j = current_density(grid, psi, THETA, IP)
Rax, Zax = magnetic_axis(grid, psi)
res["magnetic_axis_m"] = [float(Rax), float(Zax)]

fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
cs = ax[0].contourf(grid.RR, grid.ZZ, j / 1e6, 30, cmap="magma")
ax[0].contour(grid.RR, grid.ZZ, psi, 15, colors="w", linewidths=0.6)
ax[0].plot(Rax, Zax, "c+", ms=12, mew=2)
ax[0].set(title="(a) Equilibrium: flux surfaces on j_φ", xlabel="R [m]", ylabel="Z [m]", aspect="equal")
plt.colorbar(cs, ax=ax[0], label="j_φ [MA/m²]")

ax[1].loglog(ns, errs, "o-", label="linear solver (MMS)")
d = [abs(x) for x in diffs]
ax[1].loglog(ns_nl[1:], d, "s-", label="nonlinear |Δ∫ψ dA| (self-conv.)")
ax[1].loglog(ns, [errs[0] * (ns[0] / n) ** 2 for n in ns], "k--", lw=1, label="slope −2")
ax[1].set(title=f"(b) Verification: MMS order {orders[-1]:.2f}", xlabel="grid points per side", ylabel="error")
ax[1].legend(fontsize=8)

ax[2].semilogy(iters, resid, "o-")
ax[2].set(title="(c) Picard convergence (relaxed, Ip-constrained)", xlabel="iteration",
          ylabel="relative GS residual")

ax[3].bar([0, 1, 2], jnp.abs(g_ad), width=0.4, label="autodiff", color="C0")
ax[3].bar([0.4, 1.4, 2.4], jnp.abs(g_fd), width=0.4, label="finite difference", color="C1")
ax[3].set_xticks([0.2, 1.2, 2.2], ["∂ψ_ax/∂β", "∂ψ_ax/∂α", "∂ψ_ax/∂γ"])
ax[3].set(title=f"(d) Gradient check (max rel. diff {res['gradient_check']['max_rel_diff']:.1e})",
          ylabel="|derivative|")
ax[3].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "equilibrium.png", dpi=140)
(FIG / "results_equilibrium.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
