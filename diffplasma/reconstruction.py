"""Equilibrium reconstruction: infer profile parameters θ = (β, α, γ) from measurements.

Forward model  : θ  →  ψ(R, Z; θ)  →  synthetic diagnostics  d(θ)
Inverse problem: minimise  χ²(θ) = Σ ((d(θ) - d_meas) / σ)²
                 with Levenberg–Marquardt, where the Jacobian ∂d/∂θ is obtained by
                 forward-mode autodiff *through the nonlinear equilibrium solver*.
Uncertainty    : Laplace / Fisher approximation  Cov(θ) ≈ (Jᵀ Σ⁻¹ J)⁻¹ at the optimum.
Validation     : closure test on many noise realisations (vectorised with `vmap`):
                 pulls (θ̂ - θ_true)/σ̂ should be ~ N(0, 1), and 68% intervals should
                 cover the truth ~68% of the time.

Diagnostics (synthetic):
  * magnetic probes on the wall measuring the tangential poloidal field
    B_t = (1/R) ∂ψ/∂n  (ψ = 0 on the boundary, so this is the full |B_p| there)
  * an optional internal constraint: ψ sampled along the midplane, a stand-in for
    internal diagnostics (e.g. MSE-constrained flux) that see inside the plasma.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .equilibrium import Grid, solve_equilibrium


class Diagnostics(NamedTuple):
    probe_idx: jax.Array      # indices into the wall-field vector
    internal_idx: jax.Array   # R-indices along the midplane (empty → magnetics only)
    sigma_probe: float        # [T]
    sigma_internal: float     # [Wb/rad]


def wall_field(grid: Grid, psi: jax.Array) -> jax.Array:
    """Tangential poloidal field on the wall, ordered counter-clockwise (no corners)."""
    hR, hZ, R = grid.hR, grid.hZ, grid.R
    # one-sided 2nd-order derivatives along the inward normal (ψ_wall = 0)
    d_in = lambda p0, p1, p2, h: (-3 * p0 + 4 * p1 - p2) / (2 * h)
    bottom = d_in(psi[1:-1, 0], psi[1:-1, 1], psi[1:-1, 2], hZ) / R[1:-1]
    outer = d_in(psi[-1, 1:-1], psi[-2, 1:-1], psi[-3, 1:-1], hR) / R[-1]
    top = d_in(psi[1:-1, -1], psi[1:-1, -2], psi[1:-1, -3], hZ)[::-1] / R[1:-1][::-1]
    inner = d_in(psi[0, 1:-1], psi[1, 1:-1], psi[2, 1:-1], hR)[::-1] / R[0]
    return jnp.concatenate([bottom, outer, top, inner])


def make_diagnostics(grid: Grid, n_probes: int = 32, n_internal: int = 0,
                     sigma_probe: float = 1e-3, sigma_internal: float = 1e-4) -> Diagnostics:
    nR, nZ = grid.R.size, grid.Z.size
    n_wall = 2 * (nR - 2) + 2 * (nZ - 2)
    probe_idx = jnp.round(jnp.linspace(0, n_wall, n_probes, endpoint=False)).astype(int)
    internal_idx = (jnp.round(jnp.linspace(0.15, 0.85, n_internal) * (nR - 1)).astype(int)
                    if n_internal else jnp.zeros((0,), int))
    return Diagnostics(probe_idx, internal_idx, sigma_probe, sigma_internal)


def forward(grid: Grid, diag: Diagnostics, theta: jax.Array, Ip: float = 2.0e5) -> jax.Array:
    """θ → noiseless measurement vector, already divided by σ (whitened)."""
    psi = solve_equilibrium(grid, theta, Ip)
    probes = wall_field(grid, psi)[diag.probe_idx] / diag.sigma_probe
    k_mid = grid.Z.size // 2
    internal = psi[diag.internal_idx, k_mid] / diag.sigma_internal
    return jnp.concatenate([probes, internal])


def fit(grid: Grid, diag: Diagnostics, data_w: jax.Array, theta0: jax.Array,
        n_steps: int = 25, Ip: float = 2.0e5):
    """Levenberg–Marquardt on whitened data. Returns (θ̂, Cov(θ̂), χ²)."""
    model = lambda th: forward(grid, diag, th, Ip)

    def step(carry, _):
        th, mu = carry
        r = model(th) - data_w
        J = jax.jacfwd(model)(th)
        JTJ, g = J.T @ J, J.T @ r
        dth = -jnp.linalg.solve(JTJ + mu * jnp.diag(jnp.diag(JTJ)), g)
        th_try = th + dth
        better = jnp.sum((model(th_try) - data_w) ** 2) < jnp.sum(r**2)
        th = jnp.where(better, th_try, th)
        mu = jnp.where(better, mu * 0.3, mu * 5.0)
        return (th, mu), None

    (th, _), _ = jax.lax.scan(step, (theta0, jnp.asarray(1e-2)), None, length=n_steps)
    J = jax.jacfwd(model)(th)
    cov = jnp.linalg.inv(J.T @ J)
    chi2 = jnp.sum((model(th) - data_w) ** 2)
    return th, cov, chi2


def simulate_data(grid, diag, theta_true, key, Ip: float = 2.0e5):
    """Whitened noisy measurements: model/σ + N(0, 1)."""
    clean = forward(grid, diag, theta_true, Ip)
    return clean + jax.random.normal(key, clean.shape)


def closure_test(grid, diag, theta_true, theta0, n_toys: int = 200, seed: int = 0,
                 Ip: float = 2.0e5):
    """Fit many independent noise realisations in one vectorised call."""
    keys = jax.random.split(jax.random.PRNGKey(seed), n_toys)

    def one(key):
        data = simulate_data(grid, diag, theta_true, key, Ip)
        th, cov, chi2 = fit(grid, diag, data, theta0, Ip=Ip)
        return th, jnp.sqrt(jnp.diag(cov)), chi2

    return jax.jit(jax.vmap(one))(keys)
