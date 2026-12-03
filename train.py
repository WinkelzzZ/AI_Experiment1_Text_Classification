"""CIFAR-10 训练脚本。

用法示例：
    python train.py --model resnet18 --epochs 40 --aug --outdir results/resnet18_aug
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

from data_utils import get_loaders
from models import build_model, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def cosine_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--optim", default="sgd", choices=["sgd", "adam"])
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--aug", action="store_true")
    p.add_argument("--patience", type=int, default=12, help="验证集准确率早停耐心值，0 表示关闭")
    p.add_argument("--save-every", type=int, default=5, help="每 N 个 epoch 保存一次快照")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--outdir", default="results/run")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} threads={torch.get_num_threads()}", flush=True)

    train_loader, val_loader, test_loader = get_loaders(args.batch_size, args.workers, args.aug)
    model = build_model(args.model).to(device)
    print(f"model={args.model} params={count_params(model)/1e6:.2f}M", flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.optim == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
    else:
        optimizer = SGD(model.parameters(), lr=args.lr, momentum=0.9,
                        weight_decay=args.weight_decay, nesterov=True)
    scheduler = cosine_with_warmup(optimizer, args.warmup, args.epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_acc, best_epoch, bad_epochs = 0.0, 0, 0
    best_path = os.path.join(args.outdir, "best.pt")

    for epoch in range(args.epochs):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(lr)
        print(f"epoch {epoch+1:3d}/{args.epochs} lr={lr:.4f} "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} ({time.time()-t0:.1f}s)",
              flush=True)
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.outdir, f"epoch{epoch+1:02d}.pt"))
        if va_acc > best_acc:
            best_acc, best_epoch, bad_epochs = va_acc, epoch + 1, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch+1} (best {best_epoch})")
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"best_epoch={best_epoch} best_val_acc={best_acc:.4f} test_acc={test_acc:.4f}")

    meta = vars(args) | {"best_epoch": best_epoch, "best_val_acc": best_acc,
                         "test_acc": test_acc, "test_loss": test_loss,
                         "params": count_params(model)}
    with open(os.path.join(args.outdir, "history.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "history": history}, f, ensure_ascii=False, indent=2)
    print(f"saved to {args.outdir}")


if __name__ == "__main__":
    main()
