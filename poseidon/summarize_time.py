"""Collect runs_time/*/results.json into one table and one plot (mean ± std over seeds).

Usage: python poseidon/summarize_time.py --runs runs_time --out runs_time/summary.png
"""
import argparse
import collections
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPLITS = {"test": ("o-", "test"), "ood_ic": ("s--", "unseen initial state (edge current)"),
          "ood_drive": ("^:", "unseen physics (current drive)")}
STYLE = {"pretrained": ("#C2410C", "Poseidon (pretrained)"), "scratch": ("#14213D", "from scratch")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_time")
    ap.add_argument("--out", default="runs_time/summary.png")
    a = ap.parse_args()
    runs = collections.defaultdict(list)                     # (mode, n_train) -> [results]
    for p in sorted(glob.glob(os.path.join(a.runs, "*", "results.json"))):
        r = json.load(open(p))
        runs[(r["mode"], r["n_train"])].append(r)
    if not runs:
        raise SystemExit(f"no results.json under {a.runs}")

    def stat(rs, split, key):
        v = np.array([r["splits"][split][key] for r in rs])
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

    print("median relative L1 error of ψ at the final time, mean ± std over seeds")
    print(f"{'mode':11s} {'n_train':>7s} {'seeds':>5s}  " + "  ".join(f"{s + ' direct':>17s} {s + ' rollout':>17s}" for s in SPLITS))
    for (mode, n), rs in sorted(runs.items()):
        cells = []
        for s in SPLITS:
            for key in ("direct_final_median", "rollout_final_median"):
                m, sd = stat(rs, s, key)
                cells.append(f"{m:9.4f} ±{sd:6.4f}")
        print(f"{mode:11s} {n:7d} {len(rs):5d}  " + "  ".join(cells))
    any_run = next(iter(runs.values()))[0]
    print("persistence (ψ unchanged): " + ", ".join(
        f"{s} {any_run['splits'][s]['persistence_final_median']:.3f}" for s in SPLITS))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a_, key, title in ((ax[0], "direct_final_median", "one call, t_0 → t_end"),
                           (ax[1], "rollout_final_median", "autoregressive rollout")):
        for mode, (c, label) in STYLE.items():
            ns = sorted(n for m, n in runs if m == mode)
            for s, (fmt, sl) in SPLITS.items():
                if ns:
                    m, sd = zip(*(stat(runs[(mode, n)], s, key) for n in ns))
                    a_.errorbar(ns, m, yerr=sd, fmt=fmt, color=c, capsize=3, label=f"{label}: {sl}")
        a_.set(xscale="log", yscale="log", xlabel="number of training trajectories", title=title)
    ax[0].set_ylabel("median relative L1 error of ψ at t_end")
    ax[0].legend(fontsize=7)
    plt.suptitle("Resistive flux diffusion (R, Z, t): fine-tuning vs scratch")
    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
