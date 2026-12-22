"""Generate a time-dependent dataset for fine-tuning Poseidon: resistive flux diffusion in (R, Z, t).

Each sample is a trajectory ψ(R, Z, t_k), k = 0..8, on a 128 × 128 grid:
    t = 0      : a Grad–Shafranov equilibrium with random profile (β, α, γ, I_p)
    t > 0      : resistive decay with a Spitzer-like resistivity η(ψ_N) (cold edge diffuses
                 faster than the hot core); random core value, edge/core ratio and exponent
See `diffplasma/diffusion.py` for the equation and the time stepping.

Splits written to one HDF5 file:
    train / val / test : the training distribution
    ood_ic             : unseen INITIAL STATE — equilibria with an edge-localised current
                         (10–20 % of I_p), same dynamics. The input shows the difference.
    ood_drive          : unseen PHYSICS — a non-inductive current drive (15–35 % of I_p,
                         a ring at mid-radius) that is absent from training AND invisible
                         in the input. No model can predict it; the question is whether
                         its uncertainty notices.

Per split:  psi (n, T, 128, 128) [mWb/rad],  psi_axis (n, T) [mWb/rad],  params (n, 13).
The resistivity field is not stored: it is  η̂ = s (ε + (1−ε)(1−ψ_N)^p)^(−3/2)  with
ψ_N = clip(1 − ψ/ψ_axis, 1e-12, 1), which `finetune_time.py` evaluates from psi, psi_axis and params.

Usage:
    python poseidon/make_data_time.py --out data/gsdiff128.h5
"""
import argparse
import time

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from diffplasma.diffusion import evolve_flux
from diffplasma.equilibrium import axis_flux, make_grid, solve_equilibrium

RES = 128
COLUMNS = ("beta, alpha, gamma, Ip[A], edge_fraction, edge_center, edge_width, "
           "eta_core, eta_Te_edge_ratio, eta_exponent, drive_fraction, drive_center, drive_width")


def sample_params(key, n, kind):
    k = jax.random.split(key, 13)
    u = lambda kk, lo, hi: jax.random.uniform(kk, (n,), minval=lo, maxval=hi)
    theta = jnp.stack([u(k[0], 0.2, 0.8), u(k[1], 1.2, 3.0), u(k[2], 0.8, 2.5)], axis=1)
    Ip = u(k[3], 1.0e5, 3.0e5)
    eta = jnp.stack([2.0 ** u(k[7], -1.0, 1.0), u(k[8], 0.10, 0.30), u(k[9], 1.0, 2.0)], axis=1)
    edge = jnp.tile(jnp.array([0.0, 0.85, 0.06]), (n, 1))       # f = 0: no edge current
    drive = jnp.tile(jnp.array([0.0, 0.50, 0.10]), (n, 1))      # f = 0: no current drive
    if kind == "ood_ic":
        edge = jnp.stack([u(k[4], 0.10, 0.20), u(k[5], 0.80, 0.90), u(k[6], 0.05, 0.08)], axis=1)
    if kind == "ood_drive":
        drive = jnp.stack([u(k[10], 0.15, 0.35), u(k[11], 0.40, 0.60), u(k[12], 0.08, 0.12)], axis=1)
    return theta, Ip, edge, eta, drive


def make_split(grid, key, n, kind, a, batch=16):
    theta, Ip, edge, eta, drive = sample_params(key, n, kind)

    @jax.jit
    @jax.vmap
    def one(th, ip, e, et, dr):
        psi0 = solve_equilibrium(grid, th, ip, edge=e)
        d = jnp.array([dr[0] * ip, dr[1], dr[2]])               # (I_ni [A], centre, width)
        traj = evolve_flux(grid, psi0, et, s_end=a.s_end, n_snap=a.n_snap,
                           steps_per_snap=a.steps_per_snap, drive=d)
        return traj * 1e3, jax.vmap(axis_flux)(traj) * 1e3      # mWb/rad

    P, A = [], []
    for s in range(0, n, batch):
        sl = slice(s, s + batch)
        p, ax = one(theta[sl], Ip[sl], edge[sl], eta[sl], drive[sl])
        P.append(np.asarray(p, np.float32)); A.append(np.asarray(ax, np.float32))
    params = np.concatenate([np.asarray(theta), np.asarray(Ip)[:, None], np.asarray(edge),
                             np.asarray(eta), np.asarray(drive)], axis=1)
    return np.concatenate(P), np.concatenate(A), params.astype(np.float32)


def log_eta(psi, psi_axis, params):
    """log10 η̂ on the grid, from stored quantities (NumPy; shared with finetune_time.py)."""
    s, eps, p = (params[:, c][:, None, None, None] for c in (7, 8, 9))
    psin = np.clip(1.0 - psi / psi_axis[:, :, None, None], 1e-12, 1.0)
    return np.log10(s) - 1.5 * np.log10(eps + (1 - eps) * (1 - psin) ** p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gsdiff128.h5")
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--n-ood", type=int, default=128, help="size of EACH of ood_ic and ood_drive")
    ap.add_argument("--res", type=int, default=RES)
    ap.add_argument("--n-snap", type=int, default=9, help="snapshots per trajectory, including t = 0")
    ap.add_argument("--s-end", type=float, default=0.1, help="final time in units of μ0 a²/η_ref")
    ap.add_argument("--steps-per-snap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    grid = make_grid(a.res, a.res)
    splits = [("train", a.n_train), ("val", a.n_val), ("test", a.n_test),
              ("ood_ic", a.n_ood), ("ood_drive", a.n_ood)]
    keys = jax.random.split(jax.random.PRNGKey(a.seed), len(splits))
    t0 = time.time()
    with h5py.File(a.out, "w") as f:
        for (name, n), key in zip(splits, keys):
            psi, ax, params = make_split(grid, key, n, name, a)
            assert np.isfinite(psi).all(), f"non-finite values in split {name}"
            g = f.create_group(name)
            g["psi"], g["psi_axis"], g["params"] = psi, ax, params
            print(f"{name:9s}: {n} trajectories  ({time.time() - t0:.0f}s)", flush=True)
        # normalisation constants from the TRAIN split only
        tr = f["train"]
        le = log_eta(tr["psi"][:], tr["psi_axis"][:], tr["params"][:])
        f.attrs["mean_psi"], f.attrs["std_psi"] = float(np.mean(tr["psi"][:])), float(np.std(tr["psi"][:]))
        f.attrs["mean_log_eta"], f.attrs["std_log_eta"] = float(le.mean()), float(le.std())
        f.attrs["params_columns"] = COLUMNS
        f.attrs["s_end"] = a.s_end
        f.attrs["grid"] = f"{a.res}x{a.res}, R in [0.6, 1.2] m, Z in [-0.45, 0.45] m"
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
