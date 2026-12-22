"""Fine-tune Poseidon (or train the same network from scratch) on resistive flux diffusion in (R, Z, t).

Channels (input and output): [ψ, log10 η̂]. The model maps the state at time t_i and a lead
time (t_j − t_i)/t_end to the state at t_j. Training uses all pairs i ≤ j of every trajectory
("all2all", as in the Poseidon paper).

  --mode pretrained : load Poseidon weights; the input/output layers are re-initialised
  --mode scratch    : same architecture, random initialisation (the baseline)

Reported per split (test, ood_ic, ood_drive), as relative L1 errors on ψ at the final time:
  direct      : one call, t_0 → t_end
  rollout     : T − 1 autoregressive calls with the smallest lead time
  persistence : "nothing changes", ψ(t_end) = ψ(t_0) — the scale of the problem

Usage (GPU):
  python poseidon/finetune_time.py --data data/gsdiff128.h5 --model models/Poseidon-T \
      --mode pretrained --n-train 128 --steps 5000 --out runs_time/pretrained_128_s0
Quick CPU smoke test without downloaded weights:
  python poseidon/finetune_time.py --data data/gsdiff_small.h5 --tiny --mode scratch \
      --n-train 16 --steps 20 --eval-every 10 --out runs_time/smoke
"""
import argparse
import json
import math
import os
import time

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scOT.model import ScOT, ScOTConfig  # noqa: E402

NEW_LAYERS = ("embeddings.patch_embeddings", "patch_recovery")   # re-initialised for 2 channels
EVAL_SPLITS = ("test", "ood_ic", "ood_drive")


def log_eta(psi, psi_axis, params):
    """log10 η̂ on the grid (same formula as make_data_time.log_eta)."""
    s, eps, p = (params[:, c][:, None, None, None] for c in (7, 8, 9))
    psin = np.clip(1.0 - psi / psi_axis[:, :, None, None], 1e-12, 1.0)
    return np.log10(s) - 1.5 * np.log10(eps + (1 - eps) * (1 - psin) ** p)


def load_split(f, name, n=None):
    """Normalised trajectories, shape (n, T, 2, H, W)."""
    g = f[name]
    sl = slice(0, n) if n else slice(None)
    psi, ax, par = g["psi"][sl], g["psi_axis"][sl], g["params"][sl]
    le = log_eta(psi, ax, par)
    x = np.stack([(psi - f.attrs["mean_psi"]) / f.attrs["std_psi"],
                  (le - f.attrs["mean_log_eta"]) / f.attrs["std_log_eta"]], axis=2)
    return torch.from_numpy(x.astype(np.float32))


def build_model(args, device, image_size):
    if args.tiny:   # small config for a CPU smoke test (no download needed)
        if args.mode == "pretrained":
            raise SystemExit("--tiny has no pretrained weights; use --mode scratch")
        cfg = ScOTConfig(image_size=image_size, patch_size=4, num_channels=2, num_out_channels=2,
                         embed_dim=24, depths=[1, 1, 1, 1], num_heads=[2, 2, 2, 2],
                         skip_connections=[2, 2, 2, 0], window_size=16, use_conditioning=True)
        return ScOT(cfg).to(device)
    cfg = ScOTConfig.from_pretrained(args.model)
    cfg.num_channels, cfg.num_out_channels = 2, 2
    cfg.channel_slice_list_normalized_loss = None        # plain L1 loss on both channels
    if args.mode == "pretrained":
        model = ScOT.from_pretrained(args.model, config=cfg, ignore_mismatched_sizes=True)
    else:
        model = ScOT(cfg)
    return model.to(device)


@torch.no_grad()
def predict(model, x, lead, device, batch=32):
    """x: (n, 2, H, W) normalised states; lead: scalar lead time in [0, 1]."""
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch].to(device)
        t = torch.full((len(xb),), float(lead), device=device)
        out.append(model(pixel_values=xb, time=t).output.float().cpu())
    return torch.cat(out)


def rel_l1(pred_n, true_n, my, sy):
    """Per-sample relative L1 error of ψ (channel 0) in physical units."""
    p, y = pred_n[:, 0] * sy + my, true_n[:, 0] * sy + my
    return ((p - y).abs().sum(dim=(1, 2)) / y.abs().sum(dim=(1, 2))).numpy()


def direct_errors(model, X, my, sy, device):
    """Median rel-L1 of a single call t_0 → t_k, for k = 1..T−1. Returns (medians, final-time errors, final prediction)."""
    T = X.shape[1]
    med, e, p = [], None, None
    for k in range(1, T):
        p = predict(model, X[:, 0], k / (T - 1), device)
        e = rel_l1(p, X[:, k], my, sy)
        med.append(float(np.median(e)))
    return med, e, p


def rollout_errors(model, X, my, sy, device):
    """Median rel-L1 after k autoregressive steps of lead 1/(T−1), for k = 1..T−1."""
    T = X.shape[1]
    med, e, x = [], None, X[:, 0]
    for k in range(1, T):
        x = predict(model, x, 1 / (T - 1), device)
        e = rel_l1(x, X[:, k], my, sy)
        med.append(float(np.median(e)))
    return med, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/Poseidon-T", help="local folder or HF id")
    ap.add_argument("--mode", choices=["pretrained", "scratch"], required=True)
    ap.add_argument("--n-train", type=int, default=128, help="number of training TRAJECTORIES")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="body LR (default 1e-4 pretrained, 5e-4 scratch)")
    ap.add_argument("--lr-new", type=float, default=1e-3, help="LR for re-initialised in/out layers")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = "cuda"                                   # NVIDIA GPU (e.g. Baobab)
    elif torch.backends.mps.is_available():
        device = "mps"                                    # Apple-silicon GPU (Mac)
    else:
        device = "cpu"

    with h5py.File(args.data, "r") as f:
        my, sy = float(f.attrs["mean_psi"]), float(f.attrs["std_psi"])
        Xtr, Xva = load_split(f, "train", args.n_train), load_split(f, "val")
        Xev = {name: load_split(f, name) for name in EVAL_SPLITS}
    T = Xtr.shape[1]
    print(f"device={device}  train={len(Xtr)} trajectories x {T} snapshots  val={len(Xva)}  "
          + "  ".join(f"{k}={len(v)}" for k, v in Xev.items()), flush=True)

    model = build_model(args, device, Xtr.shape[-1])
    body_lr = args.lr or (1e-4 if args.mode == "pretrained" else 5e-4)
    new = [p for n, p in model.named_parameters() if n.startswith(NEW_LAYERS)]
    body = [p for n, p in model.named_parameters() if not n.startswith(NEW_LAYERS)]
    groups = [{"params": body, "lr": body_lr}, {"params": new, "lr": args.lr_new if args.mode == "pretrained" else body_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f} M  (re-initialised: {sum(p.numel() for p in new)/1e3:.1f} k)", flush=True)

    pairs = torch.tensor([(i, j) for i in range(T) for j in range(i, T)])      # all2all, i ≤ j
    best, best_state, hist, t0 = 1e9, None, [], time.time()
    g = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        model.train()
        nb = min(args.batch, len(Xtr))
        n_idx = torch.randint(0, len(Xtr), (nb,), generator=g)
        ij = pairs[torch.randint(0, len(pairs), (nb,), generator=g)]
        xb, yb = Xtr[n_idx, ij[:, 0]].to(device), Xtr[n_idx, ij[:, 1]].to(device)
        lead = ((ij[:, 1] - ij[:, 0]).float() / (T - 1)).to(device)
        loss = model(pixel_values=xb, time=lead, labels=yb).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = float(np.mean(direct_errors(model, Xva, my, sy, device)[0]))   # mean over lead times
            hist.append({"step": step, "train_loss": loss.item(), "val_direct_rel_l1": val})
            print(f"step {step:6d}  loss {loss.item():.4f}  val rel-L1 {val:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            if val < best:
                best, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    res = {"mode": args.mode, "n_train": len(Xtr), "seed": args.seed, "steps": args.steps,
           "best_val_direct_rel_l1": best, "train_time_s": time.time() - t0, "splits": {}, "history": hist}
    final = {}
    for name, X in Xev.items():
        d_med, d_err, d_pred = direct_errors(model, X, my, sy, device)
        r_med, r_err = rollout_errors(model, X, my, sy, device)
        pers = rel_l1(X[:, 0], X[:, -1], my, sy)
        res["splits"][name] = {
            "direct_final_median": d_med[-1], "direct_final_p90": float(np.percentile(d_err, 90)),
            "rollout_final_median": r_med[-1], "rollout_final_p90": float(np.percentile(r_err, 90)),
            "persistence_final_median": float(np.median(pers)),
            "direct_median_by_lead": d_med, "rollout_median_by_step": r_med}
        final[name] = (d_err, d_pred)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))

    # example figure: the median-error sample of every split, t_0 → t_end in one call
    fig, ax = plt.subplots(len(Xev), 4, figsize=(15, 3.5 * len(Xev)), squeeze=False)
    for r, (name, X) in enumerate(Xev.items()):
        e, p = final[name]
        i = int(np.argsort(e)[len(e) // 2])
        ini, tru, pre = ((a[i, 0] * sy + my).numpy() for a in (X[:, 0], X[:, -1], p))
        for c, (img, title) in enumerate([(ini, "ψ at t = 0"), (tru, "true ψ at t_end"),
                                          (pre, "predicted ψ at t_end"), (pre - tru, f"error (rel-L1 {e[i]:.3f})")]):
            im = ax[r, c].imshow(img.T, origin="lower", cmap="RdBu_r" if c == 3 else "viridis")
            ax[r, c].set_title(f"{name}: {title}", fontsize=9); ax[r, c].axis("off")
            plt.colorbar(im, ax=ax[r, c], fraction=0.046)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "examples.png"), dpi=110)


if __name__ == "__main__":
    main()
