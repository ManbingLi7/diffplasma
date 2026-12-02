"""Sim-to-real: reconstruction when the model does NOT match reality.

In the closure test of `reconstruction.py` the data come from the same model family that is
fitted. Real machines never do that. Here the "real" data are generated with two controlled
kinds of mismatch, and we ask whether the reported uncertainties are still honest.

Scenarios (how the "real" data differ from the model)
  S0  matched           : same physics as the model (control)
  S1  calibration error : every magnetic probe has an unknown gain error (3 % r.m.s.)
  S2  missing physics   : the true plasma carries an extra edge-localised current
                          (15 % of Ip, e.g. pedestal/bootstrap-like) absent from the model

Because in S2 the truth is not in the model family, "the true θ" does not exist. We therefore
judge every method on physical *quantities of interest* (QoIs) that are defined for any
equilibrium:  R_c = ∫R j dA / Ip  (current centroid)  and  ψ_axis (flux on axis).
QoI uncertainties are propagated from Cov(θ) with autodiff (delta method).

Methods (all are generalised least squares with a data covariance C, in whitened units)
  naive      : C = I                                    (trust the model completely)
  scale      : naive, then Cov(θ) × max(1, χ²/ndf)      (PDG-style scale factor)
  nuisance   : C = I + diag(σ_g² d²) on probes         (gain errors marginalised analytically)
  discrepancy: C = I + τ² K                             (Kennedy–O'Hagan-style Gaussian-process
                                                         model discrepancy; smooth along the wall
                                                         and along R; τ² estimated per shot by a
                                                         method-of-moments on the projected residuals)
  expanded   : add the suspected missing physics to the model — a free edge-current fraction f —
               with a deliberately *wrong* shape (ψ_c = 0.80, w = 0.08 instead of 0.85, 0.06),
               because in reality the exact shape is not known either.
  expanded+disc: expanded physics model *plus* the GP discrepancy for the remaining shape error
               (the full Kennedy–O'Hagan recipe: best physics model + statistical model of its error).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .equilibrium import Grid, axis_flux, current_density, solve_equilibrium
from .reconstruction import Diagnostics, wall_field

IP = 2.0e5
EDGE = jnp.array([0.15, 0.85, 0.06])      # (fraction of Ip, ψ_N centre, width)
EDGE_MODEL_SHAPE = (0.80, 0.08)          # shape assumed by the expanded model (≠ truth)
GAIN_SIGMA = 0.03
L_WALL, L_INT = 0.25, 0.10                # discrepancy correlation lengths [m]


# ------------------------------------------------------------------ measurements & QoIs
def measure(grid: Grid, diag: Diagnostics, psi: jax.Array) -> jax.Array:
    """Whitened measurement vector (probes / σ_probe, internal flux / σ_internal)."""
    probes = wall_field(grid, psi)[diag.probe_idx] / diag.sigma_probe
    internal = psi[diag.internal_idx, grid.Z.size // 2] / diag.sigma_internal
    return jnp.concatenate([probes, internal])


def qoi_from(grid: Grid, psi: jax.Array, j: jax.Array) -> jax.Array:
    """[R_c (m), ψ_axis (mWb/rad)] for any equilibrium."""
    R_c = jnp.sum(grid.RR * j) * grid.dA / IP
    return jnp.array([R_c, 1e3 * axis_flux(psi)])


def _edge_of(theta: jax.Array):
    """θ = (β, α, γ) → no edge term; θ = (β, α, γ, f) → edge term with the model's shape."""
    if theta.shape[0] == 3:
        return None
    return jnp.array([theta[3], *EDGE_MODEL_SHAPE])


def model_qoi(grid: Grid, theta: jax.Array) -> jax.Array:
    edge = _edge_of(theta)
    psi = solve_equilibrium(grid, theta[:3], IP, edge=edge)
    return qoi_from(grid, psi, current_density(grid, psi, theta[:3], IP, edge=edge))


def truth(grid: Grid, diag: Diagnostics, theta: jax.Array, scenario: str):
    """Noise-free whitened data and true QoIs for a scenario."""
    edge = EDGE if scenario == "S2" else None
    psi = solve_equilibrium(grid, theta, IP, edge=edge)
    j = current_density(grid, psi, theta, IP, edge=edge)
    return measure(grid, diag, psi), qoi_from(grid, psi, j)


# ------------------------------------------------------------------ discrepancy kernel
def wall_coordinates(grid: Grid):
    """(R, Z) of every wall node in the same ccw order as `wall_field`."""
    R, Z = np.asarray(grid.R), np.asarray(grid.Z)
    bottom = np.stack([R[1:-1], np.full(R.size - 2, Z[0])], 1)
    outer = np.stack([np.full(Z.size - 2, R[-1]), Z[1:-1]], 1)
    top = np.stack([R[1:-1][::-1], np.full(R.size - 2, Z[-1])], 1)
    inner = np.stack([np.full(Z.size - 2, R[0]), Z[1:-1][::-1]], 1)
    return np.concatenate([bottom, outer, top, inner])


def discrepancy_kernel(grid: Grid, diag: Diagnostics) -> jax.Array:
    """Unit-amplitude squared-exponential kernel (whitened units), block-diagonal:
    periodic arclength along the wall for probes, major radius for internal samples."""
    xy = wall_coordinates(grid)
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)[:-1]])
    perim = seg.sum()
    sp = s[np.asarray(diag.probe_idx)]
    d = np.abs(sp[:, None] - sp[None, :])
    d = np.minimum(d, perim - d)
    K_w = np.exp(-0.5 * (d / L_WALL) ** 2)
    Ri = np.asarray(grid.R)[np.asarray(diag.internal_idx)]
    K_i = np.exp(-0.5 * ((Ri[:, None] - Ri[None, :]) / L_INT) ** 2)
    n_w, n_i = K_w.shape[0], K_i.shape[0]
    K = np.zeros((n_w + n_i, n_w + n_i))
    K[:n_w, :n_w], K[n_w:, n_w:] = K_w, K_i
    return jnp.asarray(K)


# ------------------------------------------------------------------ generalised least squares
def gls_fit(model, data: jax.Array, theta0: jax.Array, C: jax.Array, n_steps: int = 20):
    """Levenberg–Marquardt for r = L⁻¹(model(θ) - data) with C = L Lᵀ.
    Returns θ̂, Cov(θ̂) = (Jᵀ C⁻¹ J)⁻¹ and χ² = rᵀ C⁻¹ r."""
    L = jnp.linalg.cholesky(C)
    white = lambda th: jax.scipy.linalg.solve_triangular(L, model(th) - data, lower=True)

    def step(carry, _):
        th, mu = carry
        r = white(th)
        J = jax.jacfwd(white)(th)
        JTJ = J.T @ J
        th_try = th - jnp.linalg.solve(JTJ + mu * jnp.diag(jnp.diag(JTJ)), J.T @ r)
        better = jnp.sum(white(th_try) ** 2) < jnp.sum(r**2)
        return (jnp.where(better, th_try, th), jnp.where(better, mu * 0.3, mu * 5.0)), None

    (th, _), _ = jax.lax.scan(step, (theta0, jnp.asarray(1e-2)), None, length=n_steps)
    J = jax.jacfwd(white)(th)
    r = white(th)
    return th, jnp.linalg.inv(J.T @ J), jnp.sum(r**2), J, r


def moment_tau2(J: jax.Array, r: jax.Array, K: jax.Array) -> jax.Array:
    """Method-of-moments estimate of the discrepancy variance τ² from naive-fit residuals.
    Under C = I + τ²K the projected residual r = P(noise + δ) has
    E[rᵀr] = tr(P) + τ² tr(P K P), with P = I − J (JᵀJ)⁻¹ Jᵀ."""
    P = jnp.eye(J.shape[0]) - J @ jnp.linalg.solve(J.T @ J, J.T)
    return jnp.maximum((r @ r - jnp.trace(P)) / jnp.trace(P @ K @ P), 0.0)


def reconstruct_all(grid: Grid, diag: Diagnostics, data: jax.Array, theta0: jax.Array,
                    K: jax.Array, gain_sigma: float = GAIN_SIGMA):
    """Run the four methods on one shot. Returns dict of (QoI, σ_QoI, χ²/ndf, τ²)."""
    model = lambda th: measure(grid, diag, solve_equilibrium(grid, th, IP))
    n, n_p = data.size, diag.probe_idx.size
    ndf = n - theta0.size
    I = jnp.eye(n)
    out = {}

    def summarise(th, cov):
        q = model_qoi(grid, th)
        G = jax.jacfwd(lambda t: model_qoi(grid, t))(th)
        return q, jnp.sqrt(jnp.diag(G @ cov @ G.T))

    th, cov, chi2, J, r = gls_fit(model, data, theta0, I, n_steps=25)
    q, sq = summarise(th, cov)
    out["naive"] = (q, sq, chi2 / ndf, 0.0)
    S = jnp.sqrt(jnp.maximum(1.0, chi2 / ndf))
    out["scale"] = (q, sq * S, chi2 / ndf, 0.0)

    gains_var = jnp.concatenate([(gain_sigma * data[:n_p]) ** 2, jnp.zeros(n - n_p)])
    th2, cov2, chi2b, _, _ = gls_fit(model, data, th, I + jnp.diag(gains_var), n_steps=10)
    q2, sq2 = summarise(th2, cov2)
    out["nuisance"] = (q2, sq2, chi2b / ndf, 0.0)

    tau2 = moment_tau2(J, r, K)
    th3, cov3, chi2c, _, _ = gls_fit(model, data, th, I + tau2 * K + 1e-9 * I, n_steps=10)
    q3, sq3 = summarise(th3, cov3)
    out["discrepancy"] = (q3, sq3, chi2c / ndf, tau2)

    model4 = lambda th4: measure(grid, diag, solve_equilibrium(grid, th4[:3], IP, edge=_edge_of(th4)))
    th4, cov4, chi2d, J4, r4 = gls_fit(model4, data, jnp.concatenate([th, jnp.array([0.05])]), I, n_steps=20)
    q4, sq4 = summarise(th4, cov4)
    out["expanded"] = (q4, sq4, chi2d / (ndf - 1), th4[3])

    tau2b = moment_tau2(J4, r4, K)
    th5, cov5, chi2e, _, _ = gls_fit(model4, data, th4, I + tau2b * K + 1e-9 * I, n_steps=10)
    q5, sq5 = summarise(th5, cov5)
    out["expanded+disc"] = (q5, sq5, chi2e / (ndf - 1), tau2b)
    return out


METHODS = ("naive", "scale", "nuisance", "discrepancy", "expanded", "expanded+disc")


def coverage_study(grid, diag, theta_true, theta0, scenario: str, n_toys: int = 150,
                   seed: int = 0):
    """Vectorised toys for one scenario. Returns QoI pulls, widths and τ² per method."""
    clean, q_true = truth(grid, diag, theta_true, scenario)
    K = discrepancy_kernel(grid, diag)
    n_p = diag.probe_idx.size
    keys = jax.random.split(jax.random.PRNGKey(seed), n_toys)

    def one(key):
        kn, kg = jax.random.split(key)
        d = clean
        if scenario == "S1":
            gains = 1 + GAIN_SIGMA * jax.random.normal(kg, (n_p,))
            d = d.at[:n_p].multiply(gains)
        d = d + jax.random.normal(kn, d.shape)
        res = reconstruct_all(grid, diag, d, theta0, K)
        pulls = jnp.stack([(res[m][0] - q_true) / res[m][1] for m in METHODS])
        widths = jnp.stack([res[m][1] for m in METHODS])
        chi2 = jnp.stack([res[m][2] for m in METHODS])
        return pulls, widths, chi2, res["discrepancy"][3], res["expanded"][3]

    pulls, widths, chi2, tau2, f_fit = jax.jit(jax.vmap(one))(keys)
    return dict(pulls=np.asarray(pulls), widths=np.asarray(widths),
                chi2ndf=np.asarray(chi2), tau2=np.asarray(tau2), f_fit=np.asarray(f_fit),
                q_true=np.asarray(q_true))
