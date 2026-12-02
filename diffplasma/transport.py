"""Stiff 1-D radial heat transport with a learnable closure (Universal Differential Equation).

    ∂T/∂t = (1/ρ) ∂/∂ρ ( ρ χ(g) ∂T/∂ρ ) + S(ρ),      g = -(∂T/∂ρ)/T   (normalised gradient)
    ∂T/∂ρ = 0 at ρ = 0,   T = T_edge at ρ = 1.

Ground-truth closure: a smooth *critical-gradient* model, the standard reduced picture of
turbulent ("stiff") transport in tokamaks — above a critical gradient g_c the diffusivity
rises steeply, which clamps the profile gradient near g_c:

    χ_true(g) = χ_0 + χ_s · softplus_k(g - g_c)^{3/2}

The PDE is discretised with a conservative finite-volume scheme (method of lines) and
integrated with an implicit, adaptive ESDIRK solver (Diffrax `Kvaerno5`): the diffusion
operator is stiff (fast eigenvalues ~ χ/Δρ² ≫ 1/t_profile).

UDE: χ(g) = χ_0 + softplus(MLP(g)). The MLP is trained by differentiating the loss
*through the implicit solver* against noisy synthetic profile measurements.
"""
from __future__ import annotations

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

N_CELLS = 40
CHI0, CHI_S, G_CRIT, SHARP = 0.05, 1.0, 2.5, 8.0
T_EDGE = 0.1


def softplus_k(x, k=SHARP):
    return jax.nn.softplus(k * x) / k


def chi_true(g):
    """Critical-gradient diffusivity (ground truth used to generate data)."""
    return CHI0 + CHI_S * softplus_k(g - G_CRIT) ** 1.5


class Grid1D(eqx.Module):
    rho: jax.Array        # cell centres
    rho_f: jax.Array      # interior faces
    h: float = eqx.field(static=True)


def make_grid1d(n: int = N_CELLS) -> Grid1D:
    h = 1.0 / n
    rho = (jnp.arange(n) + 0.5) * h
    return Grid1D(rho=rho, rho_f=jnp.arange(1, n) * h, h=h)


def source(grid: Grid1D, power: float):
    """Gaussian central heating, normalised so ∫ S ρ dρ = power."""
    shape = jnp.exp(-(grid.rho**2) / 0.08)
    return power * shape / jnp.sum(shape * grid.rho * grid.h)


def rhs(grid: Grid1D, T: jax.Array, chi_fn, S: jax.Array) -> jax.Array:
    """Finite-volume right-hand side dT/dt."""
    h = grid.h
    # interior faces
    dT = (T[1:] - T[:-1]) / h
    Tf = 0.5 * (T[1:] + T[:-1])
    flux_in = -grid.rho_f * chi_fn(-dT / Tf) * dT
    # edge face (ρ = 1) with Dirichlet T_edge, half-cell distance
    dT_e = (T_EDGE - T[-1]) / (h / 2)
    Tf_e = 0.5 * (T_EDGE + T[-1])
    flux_e = -1.0 * chi_fn(-dT_e / Tf_e) * dT_e
    flux = jnp.concatenate([jnp.zeros(1), flux_in, jnp.atleast_1d(flux_e)])   # ρ=0 flux = 0
    return -(flux[1:] - flux[:-1]) / (grid.rho * h) + S


def simulate(grid: Grid1D, chi_fn, power: float, T0: jax.Array, ts: jax.Array,
             rtol: float = 1e-6, atol: float = 1e-8) -> jax.Array:
    """Integrate the stiff PDE with an implicit adaptive solver; returns T at times ts."""
    S = source(grid, power)
    term = diffrax.ODETerm(lambda t, T, args: rhs(grid, T, chi_fn, S))
    sol = diffrax.diffeqsolve(
        term, diffrax.Kvaerno5(), t0=0.0, t1=ts[-1], dt0=1e-3, y0=T0,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=20_000,
    )
    return sol.ys


def initial_profile(grid: Grid1D, T_core: float = 0.3):
    return T_EDGE + (T_core - T_EDGE) * (1 - grid.rho**2)


# --------------------------------------------------------------------------- learnable closure
class NeuralChi(eqx.Module):
    """χ(g) = χ_0 + softplus(MLP(g)): positive by construction, input is the physical
    normalised gradient (so the network learns a closure law, not a profile)."""

    mlp: eqx.nn.MLP

    def __init__(self, key, width: int = 32, depth: int = 2):
        self.mlp = eqx.nn.MLP(1, 1, width, depth, activation=jax.nn.tanh, key=key)

    def __call__(self, g):
        x = (g[..., None] - 2.0) / 2.0                  # fixed input scaling
        out = jax.vmap(self.mlp)(x.reshape(-1, 1)).reshape(g.shape)
        return CHI0 + jax.nn.softplus(out) * 0.5


class ConstantChi(eqx.Module):
    """Baseline: a single constant diffusivity fitted to the same data."""

    log_chi: jax.Array

    def __call__(self, g):
        return jnp.exp(self.log_chi) * jnp.ones_like(g)
