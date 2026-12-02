"""Differentiable fixed-boundary Grad–Shafranov equilibrium solver in JAX.

Equation (cylindrical R, Z, axisymmetric):

    Δ*ψ ≡ R ∂/∂R( (1/R) ∂ψ/∂R ) + ∂²ψ/∂Z² = -μ0 R j_φ(R, ψ)

Discretisation
    Conservative second-order finite differences on a rectangular grid.

Linear solver
    The discrete operator is separable, A = D_R ⊗ I + I ⊗ D_Z, so it is solved
    *directly* by matrix diagonalisation: D_R is symmetrised with the similarity
    transform diag(R)^{1/2}, both 1-D operators are eigendecomposed once
    (`eigh`, real spectra), and each solve is four dense matmuls plus a
    pointwise division. That is O(n³) work, no iteration, GPU-friendly and
    trivially differentiable.

Nonlinear solver
    Picard iteration with under-relaxation and a total plasma current (Ip)
    constraint, written with `lax.fori_loop` so it is jit-compiled and
    differentiable in both forward and reverse mode.

Current profile (Jeon-type, as used e.g. in FreeGS):
    j_φ = λ [ β R/R0 + (1-β) R0/R ] (1 - ψ_N^α)^γ ,   λ fixed by ∫ j_φ dA = Ip
    with ψ_N = 0 on the magnetic axis and 1 on the boundary.
    θ = (β, α, γ) are the parameters we later reconstruct from measurements.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

MU0 = 4e-7 * np.pi


class Grid(eqx.Module):
    """Rectangular (R, Z) grid plus the pre-factored fast Poisson-type solver."""

    R: jax.Array            # (nR,)
    Z: jax.Array            # (nZ,)
    hR: float = eqx.field(static=True)
    hZ: float = eqx.field(static=True)
    PR: jax.Array           # eigenvectors of D_R          (nR-2, nR-2)
    PR_inv: jax.Array       # their inverse                (nR-2, nR-2)
    QZ: jax.Array           # orthonormal eigvecs of D_Z   (nZ-2, nZ-2)
    lam: jax.Array          # λ_R[:,None] + λ_Z[None,:]    (nR-2, nZ-2)

    @property
    def RR(self):
        return jnp.meshgrid(self.R, self.Z, indexing="ij")[0]

    @property
    def ZZ(self):
        return jnp.meshgrid(self.R, self.Z, indexing="ij")[1]

    @property
    def dA(self):
        return self.hR * self.hZ


def make_grid(nR=65, nZ=65, Rmin=0.6, Rmax=1.2, Zmin=-0.45, Zmax=0.45) -> Grid:
    """Build the grid and eigendecompose the 1-D operators (done once, in NumPy)."""
    R = np.linspace(Rmin, Rmax, nR)
    Z = np.linspace(Zmin, Zmax, nZ)
    hR, hZ = R[1] - R[0], Z[1] - Z[0]
    Ri = R[1:-1]
    Rp, Rm = Ri + hR / 2, Ri - hR / 2

    # D_R = diag(R) S with S symmetric tridiagonal (conservative form of d/dR (1/R d/dR))
    S = (np.diag(-(1 / Rp + 1 / Rm)) + np.diag(1 / Rp[:-1], 1) + np.diag(1 / Rp[:-1], -1)) / hR**2
    D_half = np.sqrt(Ri)
    lamR, U = np.linalg.eigh(D_half[:, None] * S * D_half[None, :])
    PR = D_half[:, None] * U                 # D_R PR = PR diag(lamR)
    PR_inv = U.T / D_half[None, :]

    m = nZ - 2
    DZ = (np.diag(-2 * np.ones(m)) + np.diag(np.ones(m - 1), 1) + np.diag(np.ones(m - 1), -1)) / hZ**2
    lamZ, QZ = np.linalg.eigh(DZ)

    return Grid(
        R=jnp.asarray(R), Z=jnp.asarray(Z), hR=float(hR), hZ=float(hZ),
        PR=jnp.asarray(PR), PR_inv=jnp.asarray(PR_inv), QZ=jnp.asarray(QZ),
        lam=jnp.asarray(lamR[:, None] + lamZ[None, :]),
    )


def apply_gs_operator(grid: Grid, psi: jax.Array) -> jax.Array:
    """Discrete Δ*ψ on interior points (used for residual checks)."""
    R, hR, hZ = grid.R, grid.hR, grid.hZ
    Ri = R[1:-1][:, None]
    Rp, Rm = Ri + hR / 2, Ri - hR / 2
    c = psi[1:-1, 1:-1]
    termR = Ri * ((psi[2:, 1:-1] - c) / Rp - (c - psi[:-2, 1:-1]) / Rm) / hR**2
    termZ = (psi[1:-1, 2:] - 2 * c + psi[1:-1, :-2]) / hZ**2
    return termR + termZ


def solve_linear(grid: Grid, rhs: jax.Array, bc: jax.Array | None = None) -> jax.Array:
    """Solve Δ*ψ = rhs (full-grid array) with Dirichlet values `bc` (default 0)."""
    hR, hZ = grid.hR, grid.hZ
    if bc is None:
        bc = jnp.zeros_like(rhs)
    Ri = grid.R[1:-1]
    Rp, Rm = Ri + hR / 2, Ri - hR / 2
    f = rhs[1:-1, 1:-1]
    f = f.at[0, :].add(-Ri[0] / Rm[0] / hR**2 * bc[0, 1:-1])
    f = f.at[-1, :].add(-Ri[-1] / Rp[-1] / hR**2 * bc[-1, 1:-1])
    f = f.at[:, 0].add(-bc[1:-1, 0] / hZ**2)
    f = f.at[:, -1].add(-bc[1:-1, -1] / hZ**2)
    y = (grid.PR_inv @ f @ grid.QZ) / grid.lam
    return bc.at[1:-1, 1:-1].set(grid.PR @ y @ grid.QZ.T)


# --------------------------------------------------------------------------- physics
R0_DEFAULT = 0.9   # reference major radius in the profile [m]


def axis_flux(psi: jax.Array) -> jax.Array:
    """Sub-grid estimate of the flux maximum: grid maximum + a separable quadratic
    (parabolic) correction in R and Z. Removes the O(h)-like jitter of a plain grid max."""
    i, k = jnp.unravel_index(jnp.argmax(psi), psi.shape)
    i = jnp.clip(i, 1, psi.shape[0] - 2)
    k = jnp.clip(k, 1, psi.shape[1] - 2)
    f0 = psi[i, k]
    corr = 0.0
    for fm, fp in ((psi[i - 1, k], psi[i + 1, k]), (psi[i, k - 1], psi[i, k + 1])):
        curv = fp - 2 * f0 + fm
        corr = corr - (fp - fm) ** 2 / (8 * jnp.where(curv < 0, curv, -1e-30))
    return f0 + corr


def normalised_flux(psi: jax.Array) -> jax.Array:
    """ψ_N: 0 on the magnetic axis, 1 on the (fixed) boundary where ψ = 0."""
    psi_axis = axis_flux(psi)
    return jnp.clip(1.0 - psi / psi_axis, 1e-12, 1.0)


def current_density(grid: Grid, psi: jax.Array, theta: jax.Array, Ip: float,
                    R0: float = R0_DEFAULT, edge: jax.Array | None = None) -> jax.Array:
    """Toroidal current density j_φ(R, ψ; θ) normalised to total current Ip [A/m²].

    `edge = (f, ψ_c, w)` optionally adds an edge-localised current carrying a fraction f
    of Ip, Gaussian in ψ_N around ψ_c with width w (e.g. a pedestal/bootstrap-like
    current). The reconstruction model does NOT contain this term, which makes it a
    controlled "missing physics" test for sim-to-real studies.
    """
    beta, alpha, gamma = theta
    RR = grid.RR
    psin = normalised_flux(psi)
    interior = jnp.ones_like(psi).at[0, :].set(0).at[-1, :].set(0).at[:, 0].set(0).at[:, -1].set(0)
    shape = (beta * RR / R0 + (1 - beta) * R0 / RR) * jnp.clip(1 - psin**alpha, 1e-12, 1.0) ** gamma
    shape = shape * interior
    j = Ip * shape / (jnp.sum(shape) * grid.dA)
    if edge is not None:
        f, c, w = edge
        bump = (R0 / RR) * jnp.exp(-0.5 * ((psin - c) / w) ** 2) * interior
        j = (1 - f) * j + f * Ip * bump / (jnp.sum(bump) * grid.dA)
    return j


@eqx.filter_jit
def solve_equilibrium(grid: Grid, theta: jax.Array, Ip: float = 2.0e5,
                      n_iter: int = 80, relax: float = 0.5,
                      edge: jax.Array | None = None) -> jax.Array:
    """Nonlinear fixed-boundary equilibrium ψ(R, Z) [Wb/rad], differentiable in θ and Ip."""
    RR = grid.RR
    area = (grid.R[-1] - grid.R[0]) * (grid.Z[-1] - grid.Z[0])
    psi0 = solve_linear(grid, -MU0 * RR * Ip / area)       # flat-current initial guess

    def body(_, psi):
        j = current_density(grid, psi, theta, Ip, edge=edge)
        psi_new = solve_linear(grid, -MU0 * RR * j)
        return (1 - relax) * psi + relax * psi_new

    return jax.lax.fori_loop(0, n_iter, body, psi0)


def gs_residual(grid: Grid, psi: jax.Array, theta: jax.Array, Ip: float = 2.0e5,
                edge: jax.Array | None = None) -> jax.Array:
    """Relative residual ‖Δ*ψ + μ0 R j_φ(ψ)‖ / ‖μ0 R j_φ‖ on interior points."""
    src = (-MU0 * grid.RR * current_density(grid, psi, theta, Ip, edge=edge))[1:-1, 1:-1]
    return jnp.linalg.norm(apply_gs_operator(grid, psi) - src) / jnp.linalg.norm(src)


# --------------------------------------------------------------------------- derived quantities
def poloidal_field(grid: Grid, psi: jax.Array):
    """B_R = -(1/R) ∂ψ/∂Z,  B_Z = (1/R) ∂ψ/∂R  (second-order central differences)."""
    dpsi_dR = jnp.gradient(psi, grid.hR, axis=0)
    dpsi_dZ = jnp.gradient(psi, grid.hZ, axis=1)
    return -dpsi_dZ / grid.RR, dpsi_dR / grid.RR


def magnetic_axis(grid: Grid, psi: jax.Array):
    """Location (R, Z) of the flux maximum on the grid."""
    i, k = jnp.unravel_index(jnp.argmax(psi), psi.shape)
    return grid.R[i], grid.Z[k]
