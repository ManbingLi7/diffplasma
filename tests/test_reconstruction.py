import jax
import jax.numpy as jnp
import numpy as np

from diffplasma.equilibrium import make_grid
from diffplasma.reconstruction import fit, forward, make_diagnostics

TRUTH = jnp.array([0.5, 2.0, 1.5])


def test_noise_free_fit_recovers_truth():
    g = make_grid(33, 33)
    d = make_diagnostics(g, 32, 16, sigma_internal=5e-5)
    data = forward(g, d, TRUTH)
    th, cov, chi2 = jax.jit(lambda x: fit(g, d, x, jnp.array([0.4, 1.7, 1.2])))(data)
    np.testing.assert_allclose(th, TRUTH, rtol=1e-4)
    assert chi2 < 1e-6
    assert jnp.all(jnp.linalg.eigvalsh(cov) > 0)


def test_internal_diagnostic_reduces_uncertainty():
    g = make_grid(33, 33)
    sig = []
    for n_int in (0, 16):
        d = make_diagnostics(g, 32, n_int, sigma_internal=5e-5)
        J = jax.jacfwd(lambda x: forward(g, d, x))(TRUTH)
        sig.append(jnp.sqrt(jnp.diag(jnp.linalg.inv(J.T @ J))))
    assert jnp.all(sig[1] < sig[0])
