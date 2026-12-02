"""Learn the turbulent heat diffusivity χ(g) from noisy profile data (UDE),
then test it out of distribution at higher heating power.

Outputs: figures/transport_ude.png, figures/results_transport.json
"""
import json
import pathlib
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax

from diffplasma.transport import (ConstantChi, NeuralChi, chi_true, initial_profile,
                                  make_grid1d, simulate)

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)

NOISE = 0.03                      # 3 % relative noise, Thomson-scattering-like
TRAIN_POWERS = jnp.array([0.5, 1.0])
TEST_POWERS = [2.0, 4.0]          # 2× and 4× the highest training power
CHANNELS = slice(0, None, 2)      # 20 measurement channels out of 40 cells

grid = make_grid1d()
ts = jnp.linspace(0.02, 1.5, 15)
T0 = initial_profile(grid)

clean = jax.vmap(lambda P: simulate(grid, chi_true, P, T0, ts))(TRAIN_POWERS)
data = clean * (1 + NOISE * jax.random.normal(jax.random.PRNGKey(0), clean.shape))


def make_loss(m):
    pred = jax.vmap(lambda P: simulate(grid, m, P, T0, ts, rtol=1e-5, atol=1e-7))(TRAIN_POWERS)
    r = (pred - data)[..., CHANNELS] / (NOISE * data[..., CHANNELS])
    return jnp.mean(r**2)          # ≈ 1 when the model fits to the noise level


def train(model, steps, lr):
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.05)
    opt = optax.adam(sched)
    state = opt.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def step(m, s):
        loss, g = eqx.filter_value_and_grad(make_loss)(m)
        upd, s = opt.update(g, s, m)
        return eqx.apply_updates(m, upd), s, loss

    hist = []
    for i in range(steps):
        model, state, loss = step(model, state)
        hist.append(float(loss))
        if i % 50 == 0:
            print(f"  step {i:4d}  loss {float(loss):.3f}", flush=True)
    return model, hist


t0 = time.time()
print("Training constant-χ baseline")
baseline, hist_b = train(ConstantChi(jnp.log(jnp.array(0.5))), 150, 5e-2)
print("Training neural closure (UDE)")
ude, hist_u = train(NeuralChi(jax.random.PRNGKey(1)), 400, 3e-3)
train_time = time.time() - t0

# ----------------------------------------------------------------- evaluation
results = {"train_time_s": train_time, "final_loss_ude": hist_u[-1],
           "final_loss_baseline": hist_b[-1], "test": {}}
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))

# (a) training curves
ax[0].semilogy(hist_u, label="neural closure (UDE)")
ax[0].semilogy(hist_b, label="constant χ baseline")
ax[0].axhline(1.0, color="k", ls=":", lw=1, label="noise level")
ax[0].set(title="(a) Training loss (χ²/N)", xlabel="Adam step")
ax[0].legend()

# (b) learned closure vs truth, with the range of g seen in training
T_all = clean.reshape(-1, clean.shape[-1])
g_seen = (-(T_all[:, 1:] - T_all[:, :-1]) / grid.h / (0.5 * (T_all[:, 1:] + T_all[:, :-1]))).ravel()
lo, hi = jnp.percentile(g_seen, 2), jnp.percentile(g_seen, 98)
gg = jnp.linspace(0.0, 7.0, 300)
ax[1].axvspan(float(lo), float(hi), color="0.9", label="gradients seen in training")
ax[1].plot(gg, chi_true(gg), "k", lw=2, label="true χ(g)")
ax[1].plot(gg, ude(gg), "C0--", lw=2, label="learned χ(g)")
ax[1].plot(gg, baseline(gg), "C1:", lw=2, label="constant χ")
ax[1].set(title="(b) Recovered closure law", xlabel="normalised gradient g = -T'/T", ylabel="χ")
ax[1].legend(fontsize=8)
inside = (gg > lo) & (gg < hi)
results["closure_rel_err_in_range"] = float(jnp.median(jnp.abs(ude(gg) - chi_true(gg))[inside] / chi_true(gg)[inside]))

# (c, d) out-of-distribution prediction at higher power (steady state)
for k, P in enumerate(TEST_POWERS):
    tsP = jnp.array([0.5, 3.0])
    true_T = simulate(grid, chi_true, P, T0, tsP)[-1]
    ude_T = simulate(grid, ude, P, T0, tsP)[-1]
    base_T = simulate(grid, baseline, P, T0, tsP)[-1]
    err_u = float(jnp.max(jnp.abs(ude_T - true_T) / true_T))
    err_b = float(jnp.max(jnp.abs(base_T - true_T) / true_T))
    results["test"][f"P={P}"] = {"max_rel_err_ude": err_u, "max_rel_err_baseline": err_b}
    a = ax[2 + k]
    a.plot(grid.rho, true_T, "k", lw=2, label="truth")
    a.plot(grid.rho, ude_T, "C0--", lw=2, label=f"UDE (max err {100*err_u:.1f}%)")
    a.plot(grid.rho, base_T, "C1:", lw=2, label=f"constant χ (max err {100*err_b:.0f}%)")
    a.set(title=f"({'cd'[k]}) Unseen heating power P = {P:g} ({P/1.0:g}× train max)",
          xlabel="ρ", ylabel="T (steady state)")
    a.legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG / "transport_ude.png", dpi=140)
(FIG / "results_transport.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
