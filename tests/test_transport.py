import equinox as eqx
import jax
import jax.numpy as jnp

from diffplasma.transport import (NeuralChi, T_EDGE, chi_true, initial_profile,
                                  make_grid1d, simulate)


def test_steady_state_power_balance():
    """At steady state the heat flux through the edge equals the injected power."""
    g = make_grid1d()
    P = 1.0
    T = simulate(g, chi_true, P, initial_profile(g), jnp.array([1.0, 6.0]))[-1]
    dT = (T_EDGE - T[-1]) / (g.h / 2)
    Tf = 0.5 * (T_EDGE + T[-1])
    edge_flux = -chi_true(-dT / Tf) * dT          # ρ = 1
    assert jnp.isclose(edge_flux, P, rtol=1e-3)


def test_profile_is_monotone_and_positive():
    g = make_grid1d()
    T = simulate(g, chi_true, 2.0, initial_profile(g), jnp.array([3.0]))[-1]
    assert jnp.all(T > T_EDGE) and jnp.all(jnp.diff(T) < 0)


def test_gradient_through_implicit_solver_is_finite():
    g = make_grid1d(20)
    model = NeuralChi(jax.random.PRNGKey(0), width=8, depth=1)
    ts = jnp.array([0.1, 0.3])

    def loss(m):
        return jnp.sum(simulate(g, m, 1.0, initial_profile(g), ts) ** 2)

    grads = eqx.filter_grad(loss)(model)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert all(jnp.all(jnp.isfinite(x)) for x in leaves)
    assert any(jnp.any(x != 0) for x in leaves)
