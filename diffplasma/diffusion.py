"""Resistive diffusion of the poloidal flux in (R, Z, t), differentiable, in JAX.

Equation. Ohm's law E_φ = η (j_φ − j_ni) with E_φ = −(1/R) ∂ψ/∂t and μ0 R j_φ = −Δ*ψ gives

    ∂ψ/∂t = (η/μ0) [ Δ*ψ + μ0 R j_ni ] ,        ψ = 0 on the wall (perfect conductor).

Without a non-inductive current j_ni the plasma current decays resistively; j_ni is an
external deposition profile, fixed in space. The resistivity
is Spitzer-like, η ∝ T_e^(−3/2), with a temperature profile tied to the *evolving* flux
surfaces,

    T_e / T_e0 = ε + (1 − ε)(1 − ψ_N)^p ,        η̂ = η / η_ref = s · (T_e / T_e0)^(−3/2) ,

so the cold edge diffuses 6–30× faster than the hot core and the problem is nonlinear
(η depends on ψ through ψ_N). Time is measured in units of τ = μ0 a² / η_ref, a = 0.3 m:

    ∂ψ/∂s = a² η̂(ψ_N) [ Δ*ψ + μ0 R j_ni ] .

Simplification: the plasma is treated as a rigid conductor. Force balance (the pressure
term of Grad–Shafranov) is not re-solved during the evolution.

Time stepping. First-order IMEX Euler. The constant-coefficient part η̄ Δ*ψ with
η̄ = max η̂ is implicit and is inverted exactly with the same matrix diagonalisation as the
equilibrium solver; the remainder (η̂ − η̄) Δ*ψ ≤ 0 is explicit, which is unconditionally
stable. One Richardson extrapolation (N and 2N steps) makes the result second order in time.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .equilibrium import MU0, R0_DEFAULT, Grid, apply_gs_operator, normalised_flux

A_MINOR = 0.3   # length used in the time unit τ = μ0 a² / η_ref [m]


def resistivity(psi: jax.Array, eta_par: jax.Array) -> jax.Array:
    """η̂(ψ_N) on the full grid. `eta_par = (s, ε, p)`: core value, edge/core T_e ratio, exponent."""
    s, eps, p = eta_par
    te = eps + (1 - eps) * (1 - normalised_flux(psi)) ** p
    return s * te ** (-1.5)


def toroidal_current(grid: Grid, psi: jax.Array) -> jax.Array:
    """j_φ = −Δ*ψ / (μ0 R) on interior points [A/m²]; zero on the wall."""
    j = -apply_gs_operator(grid, psi) / (MU0 * grid.R[1:-1, None])
    return jnp.zeros_like(psi).at[1:-1, 1:-1].set(j)


def plasma_current(grid: Grid, psi: jax.Array) -> jax.Array:
    return jnp.sum(toroidal_current(grid, psi)) * grid.dA


def driven_current(grid: Grid, psi: jax.Array, drive: jax.Array, R0: float = R0_DEFAULT) -> jax.Array:
    """Non-inductive current density j_ni: a ring on the flux surface ψ_N = c of `psi` with
    width w, carrying a total current `I_ni`. `drive = (I_ni [A], c, w)`.

    `evolve_flux` evaluates it once, on the initial flux surfaces, and keeps it fixed in
    space (an external deposition profile). Tying it to the evolving ψ_N is ill-posed: once
    the driven ring dominates, the current is hollow, ψ is flat inside the ring and the
    magnetic axis is no longer defined."""
    I_ni, c, w = drive
    psin = normalised_flux(psi)
    interior = jnp.zeros_like(psi).at[1:-1, 1:-1].set(1.0)
    bump = (R0 / grid.RR) * jnp.exp(-0.5 * ((psin - c) / w) ** 2) * interior
    return I_ni * bump / (jnp.sum(bump) * grid.dA)


def _helmholtz_solve(grid: Grid, rhs_int: jax.Array, c: jax.Array) -> jax.Array:
    """Solve (I − c Δ*) x = rhs on interior points with x = 0 on the wall."""
    y = (grid.PR_inv @ rhs_int @ grid.QZ) / (1.0 - c * grid.lam)
    return grid.PR @ y @ grid.QZ.T


def _evolve_once(grid, psi0, eta_par, drive, s_end, n_snap, steps_per_snap):
    ds = s_end / ((n_snap - 1) * steps_per_snap)
    eta_bar = eta_par[0] * eta_par[1] ** (-1.5)          # max η̂, reached on the wall
    c = ds * A_MINOR**2 * eta_bar

    src = None if drive is None else (MU0 * grid.RR * driven_current(grid, psi0, drive))[1:-1, 1:-1]

    def step(psi, _):
        eta = resistivity(psi, eta_par)[1:-1, 1:-1]
        rhs = (eta - eta_bar) * apply_gs_operator(grid, psi)
        if src is not None:
            rhs = rhs + eta * src
        new = _helmholtz_solve(grid, psi[1:-1, 1:-1] + ds * A_MINOR**2 * rhs, c)
        return jnp.zeros_like(psi).at[1:-1, 1:-1].set(new), None

    def snap(psi, _):
        psi, _ = jax.lax.scan(step, psi, None, length=steps_per_snap)
        return psi, psi

    _, traj = jax.lax.scan(snap, psi0, None, length=n_snap - 1)
    return jnp.concatenate([psi0[None], traj])


@eqx.filter_jit
def evolve_flux(grid: Grid, psi0: jax.Array, eta_par: jax.Array, s_end: float = 0.05,
                n_snap: int = 9, steps_per_snap: int = 50, drive: jax.Array | None = None,
                richardson: bool = True) -> jax.Array:
    """ψ(s_k) at `n_snap` equally spaced times in [0, s_end]; shape (n_snap, nR, nZ)."""
    coarse = _evolve_once(grid, psi0, eta_par, drive, s_end, n_snap, steps_per_snap)
    if not richardson:
        return coarse
    fine = _evolve_once(grid, psi0, eta_par, drive, s_end, n_snap, 2 * steps_per_snap)
    return 2.0 * fine - coarse
