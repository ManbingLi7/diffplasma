"""Fine-tune Poseidon (or train the same network from scratch) on the Grad–Shafranov dataset.

  --mode pretrained : load Poseidon weights; the input/output layers are re-initialised
                      for 1 input and 1 output channel, everything else is kept
  --mode scratch    : same architecture, random initialisation (the baseline)

Reports the median relative L1 error on
  test : held-out samples from the training distribution
  ood  : equilibria with an edge current never seen in training ("unseen physics")

Usage (GPU):
  python poseidon/finetune.py --data data/gs128.h5 --model models/Poseidon-T \
      --mode pretrained --n-train 128 --steps 5000 --out runs/pre_128
Quick CPU smoke test without downloaded weights:
  python poseidon/finetune.py --data data/gs_small.h5 --tiny --mode scratch --n-train 32 --steps 20 --out runs/smoke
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

NEW_LAYERS = ("embeddings.patch_embeddings", "patch_recovery")   # re-initialised for 1 channel


def load_split(f, name, n=None):
    s = f[name]["source"][: n] if n else f[name]["source"][:]
    y = f[name]["solution"][: n] if n else f[name]["solution"][:]
    ms, ss = f.attrs["mean_source"], f.attrs["std_source"]
    my, sy = f.attrs["mean_solution"], f.attrs["std_solution"]
    x = torch.from_numpy((s - ms) / ss).float()[:, None]
    yn = torch.from_numpy((y - my) / sy).float()[:, None]
    return x, yn


def build_model(args, device):
    if args.tiny:   # small config for a CPU smoke test (no download needed)
        cfg = ScOTConfig(image_size=128, patch_size=4, num_channels=1, num_out_channels=1,
                         embed_dim=24, depths=[1, 1, 1, 1], num_heads=[2, 2, 2, 2],
                         skip_connections=[2, 2, 2, 0], window_size=16, use_conditioning=True)
        if args.mode == "pretrained":
            raise SystemExit("--tiny has no pretrained weights; use --mode scratch")
        return ScOT(cfg).to(device)
    cfg = ScOTConfig.from_pretrained(args.model)
    cfg.num_channels, cfg.num_out_channels = 1, 1
    cfg.channel_slice_list_normalized_loss = None        # plain L1 loss on our single channel
    if args.mode == "pretrained":
        model = ScOT.from_pretrained(args.model, config=cfg, ignore_mismatched_sizes=True)
    else:
        model = ScOT(cfg)
    return model.to(device)


@torch.no_grad()
def predict(model, x, device, batch=32):
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch].to(device)
        t = torch.ones(len(xb), device=device)
        out.append(model(pixel_values=xb, time=t).output.float().cpu())
    return torch.cat(out)


def rel_l1(pred_n, true_n, my, sy):
    """Per-sample relative L1 error in physical units."""
    p, y = pred_n * sy + my, true_n * sy + my
    return ((p - y).abs().sum(dim=(1, 2, 3)) / y.abs().sum(dim=(1, 2, 3))).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/Poseidon-T", help="local folder or HF id")
    ap.add_argument("--mode", choices=["pretrained", "scratch"], required=True)
    ap.add_argument("--n-train", type=int, default=128)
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
        my, sy = float(f.attrs["mean_solution"]), float(f.attrs["std_solution"])
        xtr, ytr = load_split(f, "train", args.n_train)
        xva, yva = load_split(f, "val")
        xte, yte = load_split(f, "test")
        xoo, yoo = load_split(f, "ood")
    print(f"device={device}  train={len(xtr)}  val={len(xva)}  test={len(xte)}  ood={len(xoo)}", flush=True)

    model = build_model(args, device)
    body_lr = args.lr or (1e-4 if args.mode == "pretrained" else 5e-4)
    new = [p for n, p in model.named_parameters() if n.startswith(NEW_LAYERS)]
    body = [p for n, p in model.named_parameters() if not n.startswith(NEW_LAYERS)]
    groups = [{"params": body, "lr": body_lr}, {"params": new, "lr": args.lr_new if args.mode == "pretrained" else body_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f} M  (re-initialised: {sum(p.numel() for p in new)/1e3:.1f} k)", flush=True)

    best, best_state, hist, t0 = 1e9, None, [], time.time()
    g = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(0, len(xtr), (min(args.batch, len(xtr)),), generator=g)
        xb, yb = xtr[idx].to(device), ytr[idx].to(device)
        loss = model(pixel_values=xb, time=torch.ones(len(xb), device=device), labels=yb).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = float(np.median(rel_l1(predict(model, xva, device), yva, my, sy)))
            hist.append({"step": step, "train_loss": loss.item(), "val_median_rel_l1": val})
            print(f"step {step:6d}  loss {loss.item():.4f}  val rel-L1 {val:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            if val < best:
                best, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p_te, p_oo = predict(model, xte, device), predict(model, xoo, device)
    e_te, e_oo = rel_l1(p_te, yte, my, sy), rel_l1(p_oo, yoo, my, sy)
    res = {"mode": args.mode, "n_train": len(xtr), "steps": args.steps, "best_val_median_rel_l1": best,
           "test_median_rel_l1": float(np.median(e_te)), "ood_median_rel_l1": float(np.median(e_oo)),
           "test_p90_rel_l1": float(np.percentile(e_te, 90)), "ood_p90_rel_l1": float(np.percentile(e_oo, 90)),
           "train_time_s": time.time() - t0, "history": hist}
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))

    # example figure: one in-distribution and one OOD sample
    fig, ax = plt.subplots(2, 4, figsize=(15, 7))
    for r, (x, y, p, e, name) in enumerate([(xte, yte, p_te, e_te, "test"), (xoo, yoo, p_oo, e_oo, "ood")]):
        i = int(np.argsort(e)[len(e) // 2])          # the median-error sample
        tru, pre = (y[i, 0] * sy + my).numpy(), (p[i, 0] * sy + my).numpy()
        for c, (img, title) in enumerate([(x[i, 0].numpy(), "input j_φ (normalised)"), (tru, "true ψ"),
                                          (pre, "predicted ψ"), (pre - tru, f"error (rel-L1 {e[i]:.3f})")]):
            im = ax[r, c].imshow(img.T, origin="lower", cmap="RdBu_r" if c == 3 else "viridis")
            ax[r, c].set_title(f"{name}: {title}", fontsize=9); ax[r, c].axis("off")
            plt.colorbar(im, ax=ax[r, c], fraction=0.046)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "examples.png"), dpi=110)


if __name__ == "__main__":
    main()
