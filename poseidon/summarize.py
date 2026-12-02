"""Collect runs/*/results.json into one table and one plot.

Usage: python poseidon/summarize.py --runs runs --out runs/summary.png
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/summary.png")
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.runs, "*", "results.json"))):
        r = json.load(open(p))
        rows.append((r["mode"], r["n_train"], r["test_median_rel_l1"], r["ood_median_rel_l1"]))
    if not rows:
        raise SystemExit(f"no results.json under {a.runs}")
    print(f"{'mode':11s} {'n_train':>7s} {'test rel-L1':>12s} {'OOD rel-L1':>11s}")
    for m, n, te, oo in sorted(rows):
        print(f"{m:11s} {n:7d} {te:12.4f} {oo:11.4f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    style = {"pretrained": ("#C2410C", "Poseidon (pretrained)"), "scratch": ("#14213D", "same model, from scratch")}
    for mode, (c, label) in style.items():
        pts = sorted((n, te, oo) for m, n, te, oo in rows if m == mode)
        if not pts:
            continue
        n, te, oo = zip(*pts)
        ax.plot(n, te, "o-", color=c, label=f"{label}: test")
        ax.plot(n, oo, "s--", color=c, label=f"{label}: unseen physics (edge current)")
    ax.set(xscale="log", yscale="log", xlabel="number of training samples",
           ylabel="median relative L1 error", title="Grad–Shafranov: fine-tuning vs scratch")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
