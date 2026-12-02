import jax
import jax.numpy as jnp
import numpy as np

from diffplasma.equilibrium import current_density, make_grid, solve_equilibrium
from diffplasma.reconstruction import make_diagnostics
from diffplasma.simtoreal import (EDGE, IP, discrepancy_kernel, gls_fit, measure,
                                  moment_tau2)

THETA = jnp.array([0.5, 2.0, 1.5])


def test_zero_edge_fraction_reproduces_base_model():
    g = make_grid(33, 33)
    p0 = solve_equilibrium(g, THETA, IP)
    p1 = solve_equilibrium(g, THETA, IP, edge=jnp.array([0.0, 0.85, 0.06]))
    np.testing.assert_allclose(p0, p1, rtol=1e-12, atol=1e-15)


def test_edge_current_conserves_total_current():
    g = make_grid(33, 33)
    psi = solve_equilibrium(g, THETA, IP, edge=EDGE)
    j = current_density(g, psi, THETA, IP, edge=EDGE)
    assert jnp.isclose(jnp.sum(j) * g.dA, IP, rtol=1e-10)


def test_discrepancy_kernel_is_valid_covariance():
    g = make_grid(33, 33)
    K = np.asarray(discrepancy_kernel(g, make_diagnostics(g, 32, 16)))
    np.testing.assert_allclose(K, K.T)
    # smooth kernels are numerically rank-deficient; tiny negative eigenvalues are round-off
    assert np.linalg.eigvalsh(K).min() > -1e-6
    np.testing.assert_allclose(np.diag(K), 1.0)
    # what the fit actually factorises, C = I + τ² K, must be well-conditioned
    assert np.linalg.eigvalsh(np.eye(K.shape[0]) + 25.0 * K).min() > 0.5


def test_moment_estimator_is_unbiased():
    """Average of the τ² estimator over many residual draws recovers the true τ²."""
    g = make_grid(33, 33)
    K = discrepancy_kernel(g, make_diagnostics(g, 32, 16))
    n = K.shape[0]
    J = jax.random.normal(jax.random.PRNGKey(0), (n, 3))
    P = jnp.eye(n) - J @ jnp.linalg.solve(J.T @ J, J.T)
    w, V = jnp.linalg.eigh(K)
    Lk = V * jnp.sqrt(jnp.clip(w, 0.0))          # K ≈ Lk Lkᵀ (clip round-off negatives)
    tau2_true = 4.0

    def draw(key):
        k1, k2 = jax.random.split(key)
        e = jax.random.normal(k1, (n,)) + jnp.sqrt(tau2_true) * Lk @ jax.random.normal(k2, (n,))
        return moment_tau2(J, P @ e, K)

    est = jax.vmap(draw)(jax.random.split(jax.random.PRNGKey(1), 4000))
    assert abs(float(est.mean()) - tau2_true) < 0.15 * tau2_true


def test_expanded_model_recovers_edge_fraction_noise_free():
    g = make_grid(33, 33)
    d = make_diagnostics(g, 32, 16, sigma_internal=5e-5)
    edge_true = jnp.array([0.12, 0.80, 0.08])          # same shape as the model assumes
    data = measure(g, d, solve_equilibrium(g, THETA, IP, edge=edge_true))
    model = lambda th: measure(g, d, solve_equilibrium(
        g, th[:3], IP, edge=jnp.array([th[3], 0.80, 0.08])))
    th, _, chi2, _, _ = jax.jit(lambda x: gls_fit(model, x, jnp.array([0.45, 1.8, 1.3, 0.05]),
                                                  jnp.eye(x.size), n_steps=30))(data)
    np.testing.assert_allclose(th, jnp.array([0.5, 2.0, 1.5, 0.12]), rtol=2e-3)
    assert chi2 < 1e-4
