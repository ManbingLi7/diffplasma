import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffplasma.equilibrium import (MU0, current_density, gs_residual, make_grid,
                                    solve_equilibrium, solve_linear)

THETA = jnp.array([0.5, 2.0, 1.5])


def _gs_op(f):
    def op(R, Z):
        dR = jax.grad(f, 0)
        return R * jax.grad(lambda r, z: dR(r, z) / r, 0)(R, Z) + jax.grad(jax.grad(f, 1), 1)(R, Z)
    return jnp.vectorize(op)


def test_solovev_reproduced_exactly():
    """Polynomial Solov'ev solution ψ = aR⁴/8 + bZ²/2 is exact for the conservative scheme."""
    a, b = 1.3, -0.7
    exact = lambda R, Z: a * R**4 / 8 + b * Z**2 / 2
    g = make_grid(21, 25)
    psi = solve_linear(g, a * g.RR**2 + b, exact(g.RR, g.ZZ))
    assert jnp.max(jnp.abs(psi - exact(g.RR, g.ZZ))) < 1e-12


def test_second_order_convergence_mms():
    f = lambda R, Z: jnp.sin(3 * R) * jnp.cos(2 * Z) * R**2
    errs = []
    for n in (17, 33, 65):
        g = make_grid(n, n)
        psi = solve_linear(g, _gs_op(f)(g.RR, g.ZZ), f(g.RR, g.ZZ))
        errs.append(float(jnp.max(jnp.abs(psi - f(g.RR, g.ZZ)))))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(np.abs(orders - 2) < 0.05)


def test_nonlinear_solution_satisfies_pde_and_current():
    g = make_grid(49, 49)
    psi = solve_equilibrium(g, THETA, 2e5)
    assert gs_residual(g, psi, THETA, 2e5) < 1e-10
    j = current_density(g, psi, THETA, 2e5)
    assert jnp.isclose(jnp.sum(j) * g.dA, 2e5, rtol=1e-10)
    assert jnp.all(psi[0, :] == 0) and jnp.all(psi[:, -1] == 0)


def test_autodiff_matches_finite_differences():
    g = make_grid(33, 33)
    f = jax.jit(lambda th: solve_equilibrium(g, th).sum())
    ad = jax.jacfwd(f)(THETA)
    rev = jax.grad(f)(THETA)
    eps = 1e-5
    fd = jnp.array([(f(THETA.at[i].add(eps)) - f(THETA.at[i].add(-eps))) / (2 * eps) for i in range(3)])
    np.testing.assert_allclose(ad, fd, rtol=1e-6)
    np.testing.assert_allclose(rev, ad, rtol=1e-10)


@pytest.mark.parametrize("Ip", [1e5, 3e5])
def test_flux_scales_linearly_with_current(Ip):
    g = make_grid(33, 33)
    p1 = solve_equilibrium(g, THETA, 1e5)
    p2 = solve_equilibrium(g, THETA, Ip)
    np.testing.assert_allclose(p2, p1 * Ip / 1e5, rtol=1e-8, atol=1e-14)
