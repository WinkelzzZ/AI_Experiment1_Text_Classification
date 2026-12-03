"""测试集评估：混淆矩阵、每类准确率、误分类样本可视化。

用法：python evaluate.py --model resnet18 --ckpt results/resnet18_aug/best.pt \
         --outdir results/resnet18_aug --extra-ckpt name:path ...
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_utils import MEAN, STD, get_loaders
from models import build_model

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@torch.no_grad()
def collect_predictions(model, loader, device, tta=False):
    model.eval()
    ys, preds, probs = [], [], []
    for x, y in loader:
        x = x.to(device)
        out = torch.softmax(model(x), 1)
        if tta:
            out = (out + torch.softmax(model(torch.flip(x, dims=[3])), 1)) / 2
        ys.append(y)
        preds.append(out.argmax(1).cpu())
        probs.append(out.cpu())
    return torch.cat(ys).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()


def confusion_matrix(y_true, y_pred, n=10):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), CLASSES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0:
                color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=7, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class(per_class, path):
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    bars = ax.bar(range(10), per_class * 100, color="#4C72B0")
    ax.set_xticks(range(10), CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(60, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, per_class * 100):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def unnormalize(img):
    img = img * np.array(STD).reshape(3, 1, 1) + np.array(MEAN).reshape(3, 1, 1)
    return np.clip(img.transpose(1, 2, 0), 0, 1)


def plot_misclassified(loader, y_true, y_pred, probs, path, n=12, seed=0):
    """挑选置信度最高的错误样本（模型最"自信"的错误更有分析价值）。"""
    ds = loader.dataset
    wrong = np.where(y_true != y_pred)[0]
    conf = probs[wrong, y_pred[wrong]]
    order = wrong[np.argsort(-conf)][:n]
    rows, cols = 3, 4
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 5.4))
    for ax, idx in zip(axes.flat, order):
        x, _ = ds[idx]
        ax.imshow(unnormalize(x.numpy()))
        ax.set_title(f"true: {CLASSES[y_true[idx]]}\npred: {CLASSES[y_pred[idx]]} "
                     f"({probs[idx, y_pred[idx]]*100:.0f}%)", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--tta", action="store_true", help="水平翻转测试时增强")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    os.makedirs(args.outdir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader = get_loaders(num_workers=0)
    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    y_true, y_pred, probs = collect_predictions(model, test_loader, device, tta=args.tta)
    acc = (y_true == y_pred).mean()
    cm = confusion_matrix(y_true, y_pred)
    per_class = cm.diagonal() / cm.sum(1)
    print(f"test_acc={acc:.4f}")
    for c, a in zip(CLASSES, per_class):
        print(f"{c:10s} {a:.4f}")

    plot_confusion(cm, os.path.join(args.outdir, "confusion_matrix.png"))
    plot_per_class(per_class, os.path.join(args.outdir, "per_class_acc.png"))
    plot_misclassified(test_loader, y_true, y_pred, probs,
                       os.path.join(args.outdir, "misclassified.png"))

    stats = {"test_acc": float(acc), "tta": args.tta,
             "per_class_acc": {c: float(a) for c, a in zip(CLASSES, per_class)},
             "confusion_matrix": cm.tolist()}
    with open(os.path.join(args.outdir, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
