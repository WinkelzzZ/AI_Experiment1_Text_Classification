"""绘制训练曲线（可叠加多次实验对比）。

用法：python plot_curves.py --runs name1:results/a/history.json name2:results/b/history.json \
         --out results/curves.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="label:path 形式")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for spec in args.runs:
        label, path = spec.split(":", 1)
        with open(path, encoding="utf-8") as f:
            h = json.load(f)["history"]
        ep = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], label=f"{label} train", lw=1.4)
        axes[0].plot(ep, h["val_loss"], label=f"{label} val", lw=1.4, ls="--")
        axes[1].plot(ep, [a * 100 for a in h["train_acc"]], label=f"{label} train", lw=1.4)
        axes[1].plot(ep, [a * 100 for a in h["val_acc"]], label=f"{label} val", lw=1.4, ls="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
