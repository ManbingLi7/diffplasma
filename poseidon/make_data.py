"""Generate a Grad–Shafranov dataset for fine-tuning Poseidon.

Task (same shape as Poseidon's Poisson-Gauss benchmark):
    input  : toroidal current density j_φ(R, Z)   [MA/m²], 128 × 128
    output : poloidal flux ψ(R, Z)                 [mWb/rad], 128 × 128

Splits written to one HDF5 file:
    train / val / test : profiles from the training distribution
    ood                : "unseen physics" — the same profiles PLUS an edge-localised current
                         (pedestal/bootstrap-like) that never appears in training

Each sample draws (β, α, γ, I_p) at random; `ood` also draws the edge-current fraction.

Usage:
    python poseidon/make_data.py --out data/gs128.h5 --n-train 1024 --n-val 128 --n-test 256 --n-ood 256
"""
import argparse
import time

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from diffplasma.equilibrium import current_density, make_grid, solve_equilibrium

RES = 128


def sample_params(key, n, ood: bool):
    k = jax.random.split(key, 7)
    u = lambda kk, lo, hi: jax.random.uniform(kk, (n,), minval=lo, maxval=hi)
    theta = jnp.stack([u(k[0], 0.2, 0.8), u(k[1], 1.2, 3.0), u(k[2], 0.8, 2.5)], axis=1)
    Ip = u(k[3], 1.0e5, 3.0e5)
    if ood:
        edge = jnp.stack([u(k[4], 0.10, 0.20), u(k[5], 0.80, 0.90), u(k[6], 0.05, 0.08)], axis=1)
    else:
        edge = jnp.tile(jnp.array([0.0, 0.85, 0.06]), (n, 1))   # f = 0: identical to no edge term
    return theta, Ip, edge


def make_split(grid, key, n, ood, batch=32):
    theta, Ip, edge = sample_params(key, n, ood)

    @jax.jit
    @jax.vmap
    def one(th, ip, e):
        psi = solve_equilibrium(grid, th, ip, edge=e)
        j = current_density(grid, psi, th, ip, edge=e)
        return j / 1e6, psi * 1e3                       # MA/m², mWb/rad

    J, P = [], []
    for s in range(0, n, batch):
        j, p = one(theta[s:s + batch], Ip[s:s + batch], edge[s:s + batch])
        J.append(np.asarray(j, np.float32)); P.append(np.asarray(p, np.float32))
    params = np.concatenate([np.asarray(theta), np.asarray(Ip)[:, None], np.asarray(edge)], axis=1)
    return np.concatenate(J), np.concatenate(P), params.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gs128.h5")
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=128)
    ap.add_argument("--n-test", type=int, default=256)
    ap.add_argument("--n-ood", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    grid = make_grid(RES, RES)
    keys = jax.random.split(jax.random.PRNGKey(a.seed), 4)
    t0 = time.time()
    with h5py.File(a.out, "w") as f:
        for (name, n, ood), key in zip([("train", a.n_train, False), ("val", a.n_val, False),
                                        ("test", a.n_test, False), ("ood", a.n_ood, True)], keys):
            j, psi, params = make_split(grid, key, n, ood)
            g = f.create_group(name)
            g["source"], g["solution"], g["params"] = j, psi, params
            print(f"{name:5s}: {n} samples  ({time.time() - t0:.0f}s)", flush=True)
        # normalisation constants from the TRAIN split only
        tr = f["train"]
        for k in ("source", "solution"):
            f.attrs[f"mean_{k}"] = float(np.mean(tr[k][:]))
            f.attrs[f"std_{k}"] = float(np.std(tr[k][:]))
        f.attrs["params_columns"] = "beta, alpha, gamma, Ip[A], edge_fraction, edge_center, edge_width"
        f.attrs["grid"] = f"{RES}x{RES}, R in [0.6, 1.2] m, Z in [-0.45, 0.45] m"
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
